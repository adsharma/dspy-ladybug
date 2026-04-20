from __future__ import annotations

import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import TYPE_CHECKING, Any, Callable

from dspy_repl.compat import dspy, ensure_signature, get_active_lm, translate_field_type
from dspy_repl.core.base_rlm import BaseReplRLM
from dspy_repl.core.code_interpreter import CodeInterpreter
from dspy_repl.core.repl_types import REPLEntry, REPLHistory, REPLVariable
from pydantic import Field

from dspy_ladybug.interpreters.ladybug_interpreter import LadybugInterpreter

if TYPE_CHECKING:
    from dspy_repl.compat import Signature


class LadybugREPLEntry(REPLEntry):
    def format(self, index: int, max_output_chars: int = 10_000) -> str:
        reasoning_line = f"Reasoning: {self.reasoning}\n" if self.reasoning else ""
        return (
            f"=== Step {index + 1} ===\n"
            f"{reasoning_line}"
            f"Code:\n```cypher\n{self.code}\n```\n"
            f"{self.format_output(self.output, max_output_chars)}"
        )


class LadybugREPLHistory(REPLHistory):
    entries: list[LadybugREPLEntry] = Field(default_factory=list)

    def format(self) -> str:
        if not self.entries:
            return "You have not interacted with the Cypher REPL environment yet."
        return "\n".join(
            entry.format(index=i, max_output_chars=self.max_output_chars)
            for i, entry in enumerate(self.entries)
        )

    def append(
        self, *, reasoning: str = "", code: str, output: str
    ) -> LadybugREPLHistory:
        new_entry = LadybugREPLEntry(reasoning=reasoning, code=code, output=output)
        return LadybugREPLHistory(
            entries=list(self.entries) + [new_entry],
            max_output_chars=self.max_output_chars,
        )


LADYBUG_ACTION_INSTRUCTIONS_TEMPLATE = """You are tasked with producing the following outputs given the inputs {inputs}:
{output_fields}

You have access to a LadybugDB Cypher REPL environment. Write Cypher and it will be executed. You will see output, then write more Cypher based on what you learned. This is an iterative process.

Available:
- Input variables are preloaded as node tables (see variables_info). Access them via MATCH (n:varname) ...
- The graph uses an open schema (CREATE GRAPH ... ANY), so you can create nodes and relationships freely.
- llm_query("prompt") - query a sub-LLM for semantic analysis (standalone statement)
- llm_query_batched("prompt1", "prompt2", ...) - query multiple prompts concurrently, returns JSON array string
- RETURN SUBMIT({{key1: val1, key2: val2}}) - submit final output when done.

IMPORTANT: This is ITERATIVE.
1. READ VARIABLES_INFO FIRST - it shows node labels, properties, and row counts.
2. ITERATE - run small Cypher snippets and inspect outputs.
3. VERIFY BEFORE SUBMITTING - if results look wrong, revise.
4. USE llm_query FOR SEMANTICS - Cypher finds structure; llm_query handles semantic interpretation.
5. SUBMIT ONLY AFTER SEEING OUTPUTS - SUBMIT ends the current run.

SYNTAX RULES:
- This is LadybugDB Cypher (continuation of Kuzu).
- Use json_extract() or native JSON properties for JSON data.
- To submit: RETURN SUBMIT({{key1: value1, key2: value2}})
- Output ONLY valid Cypher in the code block. No extra brackets, markup or non-Cypher text.
- Use arrow-backed tables where possible for large data; the system handles this automatically.

You have max {max_llm_calls} sub-LLM calls. When done, call SUBMIT with your output."""


class LadybugRLM(BaseReplRLM):
    _RESERVED_TOOL_NAMES = frozenset({"llm_query", "llm_query_batched", "SUBMIT"})
    _CODE_FENCE_PATTERN = re.compile(r"^```(?:cypher)?\s*\n(.*)\n```\s*$", re.DOTALL)

    def __init__(
        self,
        signature: type[Signature] | str,
        max_iterations: int = 20,
        max_llm_calls: int = 50,
        max_output_chars: int = 10_000,
        verbose: bool = False,
        tools: list[Callable] | None = None,
        sub_lm: dspy.LM | None = None,
        interpreter: CodeInterpreter | None = None,
        db_path: str = ":memory:",
        graph_name: str | None = None,
        tool_timeout_seconds: float = 600.0,
        statement_timeout_seconds: float = 600.0,
    ) -> None:
        self.signature = ensure_signature(signature)
        self.sub_lm = sub_lm
        self._db_path = db_path
        self._graph_name = graph_name
        self._tool_timeout_seconds = tool_timeout_seconds
        self._statement_timeout_seconds = statement_timeout_seconds
        self._variables_info_cache_key: tuple[Any, ...] | None = None
        self._variables_info_cache_value: str | None = None
        self.last_ladybug_profile: dict[str, float] = {}
        self._run_profile: dict[str, float] = {}
        super().__init__(
            max_iterations=max_iterations,
            max_llm_calls=max_llm_calls,
            max_output_chars=max_output_chars,
            verbose=verbose,
            tools=tools,
            interpreter=interpreter,
        )
        action_sig, extract_sig = self._build_signatures()
        self.generate_action = dspy.Predict(action_sig)
        self.extract = dspy.Predict(extract_sig)

    def _new_history(self) -> LadybugREPLHistory:
        return LadybugREPLHistory(max_output_chars=self.max_output_chars)

    def _format_output(self, output: str) -> str:
        return output or "(no output - did your Cypher return rows?)"

    def _missing_outputs_hint(
        self, output_field_names: list[str], missing: set[str]
    ) -> str:
        pairs = ", ".join(f"{name}: {name}" for name in output_field_names)
        return f"[Error] Missing output fields: {sorted(missing)}. Use RETURN SUBMIT({{{pairs}}})"

    def _create_interpreter(
        self, execution_tools: dict[str, Callable]
    ) -> CodeInterpreter:
        return LadybugInterpreter(
            db_path=self._db_path,
            graph_name=self._graph_name,
            tools=execution_tools,
            output_fields=self._get_output_fields_info(),
            tool_timeout_seconds=self._tool_timeout_seconds,
            statement_timeout_seconds=self._statement_timeout_seconds,
        )

    def _variables_info_for_prompt(
        self, repl: CodeInterpreter, variables: list[REPLVariable]
    ) -> str:
        generation = -1
        if hasattr(repl, "get_profile"):
            try:
                generation = int(repl._variables_injected.__len__())
            except Exception:
                generation = -1

        cache_key = (generation, tuple((v.name, v.total_length) for v in variables))
        if (
            cache_key == self._variables_info_cache_key
            and self._variables_info_cache_value is not None
        ):
            return self._variables_info_cache_value

        all_table_info: list[dict[str, Any]] = []
        if hasattr(repl, "_conn") and repl._conn is not None:
            try:
                conn = repl._conn
                # Show node labels with counts
                result = conn.execute("CALL show_tables() RETURN *;")
                if hasattr(result, "get_as_arrow"):
                    table = result.get_as_arrow()
                    for row_idx in range(table.num_rows):
                        row = {
                            col: table.column(col)[row_idx].as_py()
                            for col in table.column_names
                        }
                        all_table_info.append(row)
                elif hasattr(result, "has_next"):
                    while result.has_next():
                        row = result.get_next()
                        if hasattr(row, "__dict__"):
                            all_table_info.append(dict(row))
                        elif isinstance(row, dict):
                            all_table_info.append(row)
                        else:
                            all_table_info.append({"info": str(row)})
            except Exception:
                pass

        if not all_table_info:
            return "\n\n".join(v.format() for v in variables)

        lines: list[str] = []
        var_names = {v.name for v in variables}
        skip = getattr(repl, "_skip_variable_tables", set())

        input_lines: list[str] = []
        schema_lines: list[str] = []

        for entry in all_table_info:
            name = entry.get("name", entry.get("table", "unknown"))
            is_input = name in var_names and name not in skip
            detail = f"- {name}"
            if "type" in entry:
                detail += f" ({entry['type']})"
            props = []
            for k in ("column_count", "rows", "comment"):
                if k in entry and entry[k] is not None:
                    props.append(f"{k}={entry[k]}")
            if props:
                detail += " -- " + ", ".join(props)
            if is_input:
                input_lines.append(detail)
            else:
                schema_lines.append(detail)

        if input_lines:
            lines.append("Input variables (node tables):\n" + "\n".join(input_lines))
        if schema_lines:
            lines.append("Database tables:\n" + "\n".join(schema_lines))

        formatted = (
            "\n\n".join(lines) if lines else "\n\n".join(v.format() for v in variables)
        )
        self._variables_info_cache_key = cache_key
        self._variables_info_cache_value = formatted
        return formatted

    def _make_llm_tools(self, max_workers: int = 8) -> dict[str, Callable]:
        state = {"call_count": 0}
        lock = threading.Lock()

        def _check_and_increment(n: int = 1) -> None:
            with lock:
                if state["call_count"] + n > self.max_llm_calls:
                    raise RuntimeError(
                        f"LLM call limit exceeded: {state['call_count']} + {n} > {self.max_llm_calls}. "
                        "Use Cypher for aggregation instead of making more LLM calls."
                    )
                state["call_count"] += n

        def _query_lm(prompt: str) -> str:
            target_lm = get_active_lm(self.sub_lm)
            if target_lm is None:
                raise RuntimeError(
                    "No LM configured. Use dspy.configure(lm=...) or pass sub_lm to LadybugRLM."
                )
            response = target_lm(prompt)
            if isinstance(response, list) and response:
                item = response[0]
                if isinstance(item, dict) and "text" in item:
                    return item["text"]
                return str(item)
            return str(response)

        def llm_query(prompt: str) -> str:
            if not prompt:
                raise ValueError("prompt cannot be empty")
            _check_and_increment(1)
            return _query_lm(prompt)

        def llm_query_batched(*prompts: str) -> str:
            if not prompts:
                return "[]"
            _check_and_increment(len(prompts))
            results: dict[int, str] = {}
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {
                    executor.submit(_query_lm, p): i for i, p in enumerate(prompts)
                }
                for future in as_completed(future_to_idx):
                    idx = future_to_idx[future]
                    try:
                        results[idx] = future.result()
                    except Exception as e:
                        results[idx] = f"[ERROR] {e}"
            ordered = [results[i] for i in range(len(prompts))]
            return json.dumps(ordered, ensure_ascii=False)

        return {"llm_query": llm_query, "llm_query_batched": llm_query_batched}

    def _build_signatures(self) -> tuple[Signature, Signature]:
        inputs_str = ", ".join(f"`{n}`" for n in self.signature.input_fields)
        final_output_pairs = ", ".join(
            f"{name}: {name}" for name in self.signature.output_fields.keys()
        )
        output_fields = "\n".join(
            f"- {translate_field_type(n, f)}"
            for n, f in self.signature.output_fields.items()
        )
        task_instructions = (
            f"{self.signature.instructions}\n\n" if self.signature.instructions else ""
        )
        tool_docs = self._format_tool_docs(self._user_tools)

        action_sig = (
            dspy.Signature(
                {},
                task_instructions
                + LADYBUG_ACTION_INSTRUCTIONS_TEMPLATE.format(
                    inputs=inputs_str,
                    final_output_pairs=final_output_pairs,
                    output_fields=output_fields,
                    max_llm_calls=self.max_llm_calls,
                )
                + tool_docs,
            )
            .append(
                "variables_info",
                dspy.InputField(
                    desc="Node labels and metadata available in Cypher REPL"
                ),
                type_=str,
            )
            .append(
                "repl_history",
                dspy.InputField(desc="Previous Cypher REPL executions and outputs"),
                type_=LadybugREPLHistory,
            )
            .append(
                "iteration",
                dspy.InputField(
                    desc="Current iteration number (1-indexed) out of max_iterations"
                ),
                type_=str,
            )
            .append(
                "reasoning",
                dspy.OutputField(
                    desc="Think step-by-step: what do you know? What remains? Plan your next Cypher action."
                ),
                type_=str,
            )
            .append(
                "code",
                dspy.OutputField(
                    desc="Cypher code to execute. Use markdown code block format."
                ),
                type_=str,
            )
        )

        extract_instructions = """Based on the REPL trajectory, extract the final outputs now.

Review your trajectory to see what information you gathered and what values you computed, then provide the final outputs."""
        extended_task_instructions = (
            "The trajectory was generated with the following objective: \n"
            + task_instructions
            + "\n"
            if task_instructions
            else ""
        )
        extract_sig = dspy.Signature(
            {**self.signature.output_fields},
            extended_task_instructions + extract_instructions,
        )
        extract_sig = extract_sig.prepend(
            "repl_history",
            dspy.InputField(desc="Your Cypher REPL interactions so far"),
            type_=LadybugREPLHistory,
        )
        extract_sig = extract_sig.prepend(
            "variables_info",
            dspy.InputField(desc="Node labels and metadata available in Cypher REPL"),
            type_=str,
        )
        return action_sig, extract_sig

    def _execute_iteration(
        self,
        repl: CodeInterpreter,
        variables: list[REPLVariable],
        history: REPLHistory,
        iteration: int,
        input_args: dict[str, Any],
        output_field_names: list[str],
    ) -> dspy.Prediction | REPLHistory:
        variables_info = self._variables_info_for_prompt(repl, variables)
        prompt_started = time.perf_counter()
        action = self.generate_action(
            variables_info=variables_info,
            repl_history=history,
            iteration=f"{iteration + 1}/{self.max_iterations}",
        )
        self._run_profile["prompt_seconds"] = (
            self._run_profile.get("prompt_seconds", 0.0)
            + time.perf_counter()
            - prompt_started
        )
        self._log_iteration(iteration, action)

        try:
            code = self._strip_code_fences(action.code)
            if not code:
                result = (
                    "[Error] Model returned empty Cypher/REPL code for this iteration."
                )
            else:
                result = repl.execute(code, variables=dict(input_args))
        except Exception as e:
            result = f"[Error] {e}"
        return self._process_execution_result(
            action, result, history, output_field_names
        )

    async def _aexecute_iteration(
        self,
        repl: CodeInterpreter,
        variables: list[REPLVariable],
        history: REPLHistory,
        iteration: int,
        input_args: dict[str, Any],
        output_field_names: list[str],
    ) -> dspy.Prediction | REPLHistory:
        variables_info = self._variables_info_for_prompt(repl, variables)
        prompt_started = time.perf_counter()
        action = await self.generate_action.acall(
            variables_info=variables_info,
            repl_history=history,
            iteration=f"{iteration + 1}/{self.max_iterations}",
        )
        self._run_profile["prompt_seconds"] = (
            self._run_profile.get("prompt_seconds", 0.0)
            + time.perf_counter()
            - prompt_started
        )
        self._log_iteration(iteration, action)

        try:
            code = self._strip_code_fences(action.code)
            if not code:
                result = (
                    "[Error] Model returned empty Cypher/REPL code for this iteration."
                )
            else:
                result = repl.execute(code, variables=dict(input_args))
        except Exception as e:
            result = f"[Error] {e}"
        return self._process_execution_result(
            action, result, history, output_field_names
        )

    def _sync_last_profile(self, repl: CodeInterpreter) -> None:
        interpreter_profile: dict[str, float] = {}
        if hasattr(repl, "get_profile"):
            try:
                interpreter_profile = repl.get_profile()
            except Exception:
                interpreter_profile = {}
        self.last_ladybug_profile = {**interpreter_profile, **self._run_profile}

    def forward(self, **input_args: Any) -> dspy.Prediction:
        self._validate_inputs(input_args)
        self._variables_info_cache_key = None
        self._variables_info_cache_value = None
        self._run_profile = {"prompt_seconds": 0.0}
        output_field_names = list(self.signature.output_fields.keys())
        execution_tools = self._prepare_execution_tools()
        variables = self._build_variables(**input_args)

        with self._interpreter_context(execution_tools) as repl:
            history = self._new_history()
            for iteration in range(self.max_iterations):
                result = self._execute_iteration(
                    repl, variables, history, iteration, input_args, output_field_names
                )
                if isinstance(result, dspy.Prediction):
                    self._sync_last_profile(repl)
                    return result
                history = result
            variables_info = self._variables_info_for_prompt(repl, variables)
            self._sync_last_profile(repl)
            return self._extract_fallback(variables_info, history, output_field_names)

    async def aforward(self, **input_args: Any) -> dspy.Prediction:
        self._validate_inputs(input_args)
        self._variables_info_cache_key = None
        self._variables_info_cache_value = None
        self._run_profile = {"prompt_seconds": 0.0}
        output_field_names = list(self.signature.output_fields.keys())
        execution_tools = self._prepare_execution_tools()
        variables = self._build_variables(**input_args)

        with self._interpreter_context(execution_tools) as repl:
            history = self._new_history()
            for iteration in range(self.max_iterations):
                result = await self._aexecute_iteration(
                    repl, variables, history, iteration, input_args, output_field_names
                )
                if isinstance(result, dspy.Prediction):
                    self._sync_last_profile(repl)
                    return result
                history = result
            variables_info = self._variables_info_for_prompt(repl, variables)
            self._sync_last_profile(repl)
            return await self._aextract_fallback(
                variables_info, history, output_field_names
            )
