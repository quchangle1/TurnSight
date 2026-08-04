"""High-throughput batch evaluation for ToolHop with vLLM.

The model is loaded once by vLLM and all active samples in the same dialogue
round are submitted in large batches. Tool calls are executed concurrently on
the CPU, then their results are fed back to the next vLLM generation round.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable

import json_repair
from func_timeout import func_set_timeout
from vllm import LLM, SamplingParams


DIRECT_PROMPT = (
    "You will be asked a question, and should provide a short answer.\n"
    "If the answer is a date, format is as follows: YYYY-MM-DD (ISO standard)\n"
    "If the answer is a name, format it as follows: Firstname Lastname\n"
    "If the answer contains any number, format it as a number, not a word, "
    "and only output that number. Do not include leading 0s.\n\n"
    "Please provide the answer in the following format: "
    "<answer>your answer here</answer>\n"
    "Answer as short as possible.\nQuestion: {question}"
)

MANDATORY_PROMPT = (
    "You will be asked a question with some tools, and should provide a short "
    "final answer.\nPlease note that you must call the tool at every step, "
    "you must not use your own knowledge. Your final answer must also be "
    "returned from the tool.\n"
    "If the final answer is a date, format is as follows: YYYY-MM-DD "
    "(ISO standard)\nIf the final answer is a name, format it as follows: "
    "Firstname Lastname\nIf the final answer contains any number, format it "
    "as a number, not a word, and only output that number. Do not include "
    "leading 0s.\n\nPlease provide the final answer in the following format: "
    "<answer>final answer here</answer>\nAnswer as short as possible.\n"
    "Question: {question}"
)

FREE_PROMPT = (
    "You will be asked a question with some tools, and should provide a short "
    "final answer.\nIf the final answer is a date, format is as follows: "
    "YYYY-MM-DD (ISO standard)\nIf the final answer is a name, format it as "
    "follows: Firstname Lastname\nIf the final answer contains any number, "
    "format it as a number, not a word, and only output that number. Do not "
    "include leading 0s.\n\nPlease provide the final answer in the following "
    "format: <answer>final answer here</answer>\nAnswer as short as possible.\n"
    "Question: {question}"
)


def batched(items: list[dict[str, Any]], batch_size: int) -> Iterable[list[dict[str, Any]]]:
    """Yield large submission batches; 0 submits the whole dialogue round."""
    size = len(items) if batch_size == 0 else batch_size
    for start in range(0, len(items), max(1, size)):
        yield items[start : start + size]


def tool_schemas(sample: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"type": "function", "function": copy.deepcopy(tool)}
        for tool in sample["tools"].values()
    ]


def new_tool_call(name: str, arguments: Any) -> dict[str, Any]:
    if not isinstance(arguments, dict):
        arguments = json_repair.loads(arguments)
    return {
        "id": f"call_{uuid.uuid4().hex}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False),
        },
    }


def parse_qwen25(text: str) -> dict[str, Any]:
    response: dict[str, Any] = {"role": "assistant", "content": text.strip(), "tool_calls": []}
    first_tool = text.find("<tool_call>")
    if first_tool != -1:
        response["content"] = text[:first_tool].strip()
    for block in text.split("<tool_call>")[1:]:
        payload = block.split("</tool_call>", 1)[0].strip()
        if not payload:
            continue
        try:
            call = json_repair.loads(payload)
            response["tool_calls"].append(
                new_tool_call(call["name"], call.get("arguments", {}))
            )
        except Exception:
            continue
    if not response["tool_calls"]:
        response["content"] = text.strip()
    return response


def parse_llama31(text: str) -> dict[str, Any]:
    response: dict[str, Any] = {"role": "assistant", "content": text.strip(), "tool_calls": []}
    payload = text.strip()
    if "<|python_tag|>" in payload:
        prefix, payload = payload.split("<|python_tag|>", 1)
        response["content"] = prefix.strip()
        payload = payload.strip()
    payload = payload.removeprefix("<|eom_id|>").strip()
    try:
        calls = json_repair.loads(payload)
        if isinstance(calls, dict):
            calls = [calls]
        for call in calls:
            # Llama templates in the wild use both `arguments` and `parameters`.
            arguments = call.get("arguments", call.get("parameters", {}))
            response["tool_calls"].append(new_tool_call(call["name"], arguments))
    except Exception:
        pass
    if not response["tool_calls"]:
        response["content"] = text.strip()
    return response


def parse_output(text: str, series: str) -> dict[str, Any]:
    if series == "qwen25":
        return parse_qwen25(text)
    if series == "llama31":
        return parse_llama31(text)
    raise ValueError(f"Unsupported model series: {series}")


@func_set_timeout(10)
def execute_func(functions: list[str], function_name: str, function_args: dict[str, Any]) -> Any:
    """Execute the matching benchmark function in an isolated namespace."""
    for source in functions:
        prefix, separator, suffix = source.partition("def")
        if not separator:
            continue
        candidate = suffix.split("(", 1)[0].strip()
        if candidate != function_name:
            continue
        namespace: dict[str, Any] = {}
        exec(prefix + separator + suffix, namespace, namespace)
        return namespace[function_name](**function_args)
    raise KeyError(f"Tool function not found: {function_name}")


def get_feedback(tool_calls: list[dict[str, Any]], functions: list[str]) -> list[dict[str, Any]]:
    feedback = []
    for tool_call in tool_calls:
        function = tool_call.get("function", {})
        function_name = function.get("name", "<unknown>")
        try:
            arguments = json.loads(function.get("arguments", "{}"))
            result = execute_func(functions, function_name, arguments)
            content = json.dumps(result, ensure_ascii=False)
        except Exception as exc:
            content = f"an error occurred when calling {function_name}: {exc}"
        feedback.append(
            {
                "role": "tool",
                "content": content,
                "tool_call_id": tool_call["id"],
            }
        )
    return feedback


def initial_messages(sample: dict[str, Any], scenario: str) -> list[dict[str, Any]]:
    if sample.get("messages"):
        return copy.deepcopy(sample["messages"])
    prompts = {
        "Direct": DIRECT_PROMPT,
        "Mandatory": MANDATORY_PROMPT,
        "Free": FREE_PROMPT,
    }
    return [
        {
            "role": "user",
            "content": prompts[scenario].format(question=sample["question"]),
        }
    ]


def score_sample(sample: dict[str, Any]) -> None:
    sample["answer_correct"] = 0
    messages = sample.get("messages", [])
    if not messages:
        return

    assistant_messages = [message for message in messages if message.get("role") == "assistant"]
    if not assistant_messages:
        return
    solution_text = assistant_messages[-1].get("content", "") or ""
    if "<answer>" in solution_text:
        solution_text = solution_text.split("<answer>", 1)[1]
        solution_text = solution_text.split("</answer>", 1)[0]

    ground_truth_text = str(sample["answer"])
    try:
        if ast.literal_eval(ground_truth_text.strip()) == ast.literal_eval(solution_text.strip()):
            sample["answer_correct"] = 1
            return
    except (ValueError, SyntaxError):
        expected = ground_truth_text.removesuffix(".0").lower()
        actual = solution_text.removesuffix(".0").replace(",", "").lower()
        if expected in actual:
            sample["answer_correct"] = 1
            return

    # Mandatory mode may end immediately after the tool returned the answer.
    if messages[-1].get("role") == "tool":
        expected = ground_truth_text.removesuffix(".0").lower()
        tool_content = str(messages[-1].get("content", ""))
        actual = tool_content.removesuffix(".0").replace(",", "").lower()
        if expected in actual:
            sample["answer_correct"] = 1


def build_prompt(
    sample: dict[str, Any],
    tokenizer: Any,
    scenario: str,
    enable_thinking: bool,
) -> str:
    tools = None if scenario == "Direct" else tool_schemas(sample)
    template_kwargs = {
        "tools": tools,
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if not enable_thinking:
        template_kwargs["enable_thinking"] = False
    return tokenizer.apply_chat_template(sample["messages"], **template_kwargs)


def process_batch(
    batch: list[dict[str, Any]],
    *,
    engine: LLM,
    tokenizer: Any,
    sampling_params: SamplingParams,
    scenario: str,
    series: str,
    enable_thinking: bool,
    tool_pool: ThreadPoolExecutor,
    show_progress: bool,
) -> list[dict[str, Any]]:
    prompts = [
        build_prompt(sample, tokenizer, scenario, enable_thinking)
        for sample in batch
    ]
    results = engine.generate(prompts, sampling_params, use_tqdm=show_progress)
    responses = [parse_output(result.outputs[0].text, series) for result in results]

    feedback_futures = []
    for sample, response in zip(batch, responses):
        sample["messages"].append(response)
        if response["tool_calls"] and scenario != "Direct":
            feedback_futures.append(
                (
                    sample,
                    tool_pool.submit(get_feedback, response["tool_calls"], sample["functions"]),
                )
            )
    for sample, future in feedback_futures:
        sample["messages"].extend(future.result())
    return responses


def evaluate(
    data: list[dict[str, Any]],
    args: argparse.Namespace,
    engine: LLM,
    tokenizer: Any,
    sampling_params: SamplingParams,
    completed_ids: set[Any],
    output_handle: Any,
) -> None:
    active = []
    for sample in data:
        if sample["id"] in completed_ids:
            continue
        sample["messages"] = initial_messages(sample, args.scenario)
        sample["turn"] = 0
        active.append(sample)

    with ThreadPoolExecutor(max_workers=args.tool_workers) as tool_pool:
        while active:
            next_active = []
            for batch in batched(active, args.batch_size):
                responses = process_batch(
                    batch,
                    engine=engine,
                    tokenizer=tokenizer,
                    sampling_params=sampling_params,
                    scenario=args.scenario,
                    series=args.series,
                    enable_thinking=args.enable_thinking,
                    tool_pool=tool_pool,
                    show_progress=not args.disable_tqdm,
                )
                for sample, response in zip(batch, responses):
                    finished = (
                        not response["tool_calls"]
                        or sample["turn"] >= args.max_turns - 1
                        or args.scenario == "Direct"
                    )
                    if finished:
                        score_sample(sample)
                        output_handle.write(json.dumps(sample, ensure_ascii=False) + "\n")
                        output_handle.flush()
                    else:
                        sample["turn"] += 1
                        next_active.append(sample)
            active = next_active


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["Direct", "Mandatory", "Free"], default="Direct")
    parser.add_argument("--series", choices=["llama31", "qwen25"], default="qwen25")
    parser.add_argument("--model-path", "--model_path", dest="model_path", required=True)
    parser.add_argument("--input-file", "--input_file", dest="input_file", default="../data/ToolHop.json")
    parser.add_argument("--output-file", "--output_file", dest="output_file", required=True)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output file instead of resuming completed sample IDs.",
    )

    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=256, help="Prompts submitted per generate call; 0 submits the whole round")
    parser.add_argument("--tool-workers", type=int, default=min(32, (os.cpu_count() or 1) + 4))
    parser.add_argument("--max-turns", "--max_turns", dest="max_turns", type=int, default=9)
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument(
        "--enable-thinking",
        action="store_true",
        help=(
            "Enable Qwen3 thinking mode. Disabled by default because long reasoning "
            "can consume max_tokens before the model emits <tool_call>."
        ),
    )

    parser.add_argument("--tensor-parallel-size", "--tensor_parallel_size", dest="tensor_parallel_size", type=int, default=1)
    parser.add_argument("--pipeline-parallel-size", type=int, default=1)
    parser.add_argument("--gpu-memory-utilization", "--gpu_memory_utilization", dest="gpu_memory_utilization", type=float, default=0.90)
    parser.add_argument("--max-model-len", "--max_model_len", dest="max_model_len", type=int)
    parser.add_argument("--max-num-seqs", type=int, default=256)
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--quantization")
    parser.add_argument("--disable-prefix-caching", action="store_true")
    parser.add_argument("--enforce-eager", action="store_true")
    parser.add_argument("--disable-tqdm", action="store_true")
    return parser.parse_args()


def stop_token_ids(tokenizer: Any, series: str) -> list[int]:
    special_tokens = (
        ["<|im_end|>", "<|endoftext|>"]
        if series == "qwen25"
        else ["<|end_of_text|>", "<|eom_id|>", "<|eot_id|>"]
    )
    ids = {tokenizer.eos_token_id}
    for token in special_tokens:
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is not None and token_id != tokenizer.unk_token_id:
            ids.add(token_id)
    return sorted(token_id for token_id in ids if token_id is not None)


def main() -> None:
    args = parse_arguments()
    if args.batch_size < 0:
        raise ValueError("--batch-size must be 0 or a positive integer")
    if args.tool_workers < 1:
        raise ValueError("--tool-workers must be at least 1")
    if args.max_turns < 1:
        raise ValueError("--max-turns must be at least 1")

    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    with open(args.input_file, "r", encoding="utf-8") as input_handle:
        data = json.load(input_handle)

    completed_ids = set()
    if args.overwrite:
        open(args.output_file, "w", encoding="utf-8").close()
    elif os.path.exists(args.output_file):
        with open(args.output_file, "r", encoding="utf-8") as output_handle:
            for line in output_handle:
                if line.strip():
                    completed_ids.add(json.loads(line)["id"])

    llm_kwargs = {
        "model": args.model_path,
        "tensor_parallel_size": args.tensor_parallel_size,
        "pipeline_parallel_size": args.pipeline_parallel_size,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_num_seqs": args.max_num_seqs,
        "dtype": args.dtype,
        "trust_remote_code": True,
        "enable_prefix_caching": not args.disable_prefix_caching,
        "enforce_eager": args.enforce_eager,
    }
    if args.max_model_len is not None:
        llm_kwargs["max_model_len"] = args.max_model_len
    if args.quantization:
        llm_kwargs["quantization"] = args.quantization

    # This is the only model construction in the process: vLLM loads it once.
    engine = LLM(**llm_kwargs)
    tokenizer = engine.get_tokenizer()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    sampling_params = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_tokens,
        stop_token_ids=stop_token_ids(tokenizer, args.series),
    )
    with open(args.output_file, "a", encoding="utf-8") as output_handle:
        evaluate(
            data,
            args,
            engine,
            tokenizer,
            sampling_params,
            completed_ids,
            output_handle,
        )


if __name__ == "__main__":
    main()
