# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from typing import cast

import pytest

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.chat_completion.stream_processor import (
    ChatStreamProcessor,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.openai.responses.utils import build_response_output_items
from vllm.exceptions import VLLMValidationError
from vllm.parser.kimi_k3 import KimiK3Parser
from vllm.parser.parser_manager import ParserManager
from vllm.reasoning.kimi_k3_reasoning_parser import KimiK3ReasoningParser
from vllm.tokenizers.protocol import TokenizerLike
from vllm.tool_parsers.kimi_k3_tool_parser import (
    KimiK3ToolParser,
    _JSONStreamNormalizer,
)

OPEN = "<|open|>"
CLOSE = "<|close|>"
SEP = "<|sep|>"
THINK_OPEN = f"{OPEN}think{SEP}"
THINK_CLOSE = f"{CLOSE}think{SEP}"
RESPONSE_CLOSE = f"{CLOSE}response{SEP}"


class DummyTokenizer:
    def get_vocab(self) -> dict[str, int]:
        return {}

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        if text == THINK_OPEN:
            return [1, 2, 3]
        if text == THINK_CLOSE:
            return [4, 2, 3]
        return [ord(ch) for ch in text]


def _dummy_tokenizer() -> TokenizerLike:
    return cast(TokenizerLike, DummyTokenizer())


class KimiK3DelegatingParser(KimiK3Parser):
    reasoning_parser_cls = KimiK3ReasoningParser
    tool_parser_cls = KimiK3ToolParser


def test_parser_manager_selects_kimi_k3_parser():
    parser_cls = ParserManager.get_parser(
        tool_parser_name="kimi_k3",
        reasoning_parser_name="kimi_k3",
        enable_auto_tools=True,
    )

    assert parser_cls is not None
    assert issubclass(parser_cls, KimiK3Parser)
    assert parser_cls.reasoning_parser_cls is KimiK3ReasoningParser
    assert parser_cls.tool_parser_cls is KimiK3ToolParser


def _request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="test-model",
        messages=[],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "calc",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        tool_choice="auto",
    )


def _named_request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="test-model",
        messages=[],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "calc",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        tool_choice={"type": "function", "function": {"name": "calc"}},
    )


def _responses_request(*, tool_choice="auto") -> ResponsesRequest:
    return ResponsesRequest.model_validate(
        {
            "model": "test-model",
            "input": "Call the calc tool.",
            "tools": [
                {
                    "type": "function",
                    "name": "calc",
                    "parameters": {"type": "object", "properties": {}},
                }
            ],
            "tool_choice": tool_choice,
        }
    )


def _arg(key: str, typ: str, value: str) -> str:
    return f'{OPEN}argument key="{key}" type="{typ}"{SEP}{value}{CLOSE}argument{SEP}'


def _call(tool: str, index: int, *args: str) -> str:
    body = "".join(args)
    return f'{OPEN}call tool="{tool}" index="{index}"{SEP}{body}{CLOSE}call{SEP}'


def _response(content: str) -> str:
    return f"{OPEN}response{SEP}{content}{RESPONSE_CLOSE}"


def _tools(*calls: str) -> str:
    return f"{OPEN}tools{SEP}{''.join(calls)}{CLOSE}tools{SEP}"


def _stream(parser: KimiK3ToolParser, output: str, chunk_size: int):
    request = _request()
    previous_text = ""
    messages: list[DeltaMessage] = []
    for chunk_start in range(0, len(output), chunk_size):
        delta_text = output[chunk_start : chunk_start + chunk_size]
        current_text = previous_text + delta_text
        message = parser.extract_tool_calls_streaming(
            previous_text, current_text, delta_text, [], [], [], request
        )
        if message is not None:
            messages.append(message)
        previous_text = current_text
    return messages


def _streamed_functions(messages: list[DeltaMessage]) -> list[dict[str, str]]:
    functions: list[dict[str, str]] = []
    for message in messages:
        for call in message.tool_calls or []:
            assert call.function is not None
            if call.index == len(functions):
                assert call.id is not None
                assert call.function.name is not None
                functions.append({"name": call.function.name, "arguments": ""})
            else:
                assert call.index == len(functions) - 1
                assert call.function.name is None
            functions[call.index]["arguments"] += call.function.arguments or ""
    return functions


def test_extract_tool_calls_with_response_and_typed_arguments():
    parser = KimiK3ToolParser(_dummy_tokenizer())

    output = _response("answer") + _tools(
        _call(
            "calc",
            1,
            _arg("x", "number", "1"),
            _arg("flag", "boolean", "true"),
            _arg("text", "string", "raw"),
        )
    )
    extracted = parser.extract_tool_calls(output, _request())

    assert extracted.tools_called is True
    assert extracted.content == "answer"
    assert len(extracted.tool_calls) == 1
    tool_call = extracted.tool_calls[0]
    assert tool_call.function.name == "calc"
    assert json.loads(tool_call.function.arguments) == {
        "x": 1,
        "flag": True,
        "text": "raw",
    }


def test_delegating_parser_preserves_tool_calls_after_reasoning():
    parser = KimiK3DelegatingParser(_dummy_tokenizer())
    output = (
        f"{THINK_OPEN}step{THINK_CLOSE}"
        + _response("answer")
        + _tools(_call("calc", 1, _arg("x", "number", "1")))
    )

    reasoning, content, tool_calls = parser.parse(
        output,
        _request(),
        enable_auto_tools=True,
    )

    assert reasoning == "step"
    assert content == "answer"
    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert tool_calls[0].name == "calc"
    assert json.loads(tool_calls[0].arguments) == {"x": 1}


def test_delegating_parser_required_tool_choice_uses_xtml_parser():
    parser = KimiK3DelegatingParser(_dummy_tokenizer())
    request = _request().model_copy(update={"tool_choice": "required"})
    output = (
        f"{THINK_OPEN}step{THINK_CLOSE}"
        + _response("")
        + _tools(_call("calc", 1, _arg("x", "number", "1")))
    )

    reasoning, content, tool_calls = parser.parse(
        output,
        request,
        enable_auto_tools=True,
    )

    assert reasoning == "step"
    assert content is None
    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert tool_calls[0].name == "calc"
    assert json.loads(tool_calls[0].arguments) == {"x": 1}


def test_delegating_parser_named_tool_choice_uses_xtml_parser():
    parser = KimiK3DelegatingParser(_dummy_tokenizer())
    output = (
        f"{THINK_OPEN}step{THINK_CLOSE}"
        + _response("")
        + _tools(_call("calc", 1, _arg("x", "number", "1")))
    )

    reasoning, content, tool_calls = parser.parse(
        output,
        _named_request(),
        enable_auto_tools=True,
    )

    assert reasoning == "step"
    assert content is None
    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert tool_calls[0].name == "calc"
    assert json.loads(tool_calls[0].arguments) == {"x": 1}


def test_delegating_parser_auto_no_call_strips_consumed_response_prefix():
    parser = KimiK3DelegatingParser(
        _dummy_tokenizer(), chat_template_kwargs={"thinking": False}
    )
    request = _request().model_copy(
        update={"chat_template_kwargs": {"thinking": False}}
    )

    reasoning, content, tool_calls = parser.parse(
        f"answer{RESPONSE_CLOSE}",
        request,
        enable_auto_tools=True,
    )

    assert reasoning is None
    assert content == "answer"
    assert tool_calls is None


def test_delegating_parser_required_call_strips_consumed_response_prefix():
    parser = KimiK3DelegatingParser(
        _dummy_tokenizer(), chat_template_kwargs={"thinking": False}
    )
    request = _request().model_copy(
        update={
            "tool_choice": "required",
            "chat_template_kwargs": {"thinking": False},
        }
    )
    output = RESPONSE_CLOSE + _tools(_call("calc", 1, _arg("x", "number", "1")))

    reasoning, content, tool_calls = parser.parse(
        output,
        request,
        enable_auto_tools=True,
    )

    assert reasoning is None
    assert content is None
    assert tool_calls is not None
    assert len(tool_calls) == 1
    assert tool_calls[0].name == "calc"
    assert json.loads(tool_calls[0].arguments) == {"x": 1}


def test_delegating_parser_truncated_tools_do_not_leak_xtml():
    parser = KimiK3DelegatingParser(
        _dummy_tokenizer(), chat_template_kwargs={"thinking": False}
    )
    request = _request().model_copy(
        update={
            "tool_choice": "required",
            "chat_template_kwargs": {"thinking": False},
        }
    )

    reasoning, content, tool_calls = parser.parse(
        (f'{RESPONSE_CLOSE}{OPEN}tools{SEP}{OPEN}call tool="calc" index="1"'),
        request,
        enable_auto_tools=True,
    )

    assert reasoning is None
    assert content is None
    assert tool_calls is None


def test_extract_tool_calls_unescapes_attributes():
    parser = KimiK3ToolParser(_dummy_tokenizer())

    output = _tools(_call("a&amp;b&quot;c", 1, _arg("k&amp;q", "string", "v")))
    extracted = parser.extract_tool_calls(output, _request())

    assert extracted.tools_called is True
    assert extracted.tool_calls[0].function.name == 'a&b"c'
    assert json.loads(extracted.tool_calls[0].function.arguments) == {"k&q": "v"}


def test_extract_tool_calls_allows_less_than_in_attributes():
    parser = KimiK3ToolParser(_dummy_tokenizer())

    output = _tools(_call("calc<beta", 1, _arg("foo<bar", "string", "raw")))
    extracted = parser.extract_tool_calls(output, _request())

    assert extracted.tools_called is True
    assert extracted.tool_calls[0].function.name == "calc<beta"
    assert json.loads(extracted.tool_calls[0].function.arguments) == {"foo<bar": "raw"}


def test_extract_content_from_whitespace_degraded_markers():
    parser = KimiK3ToolParser(_dummy_tokenizer())

    extracted = parser.extract_tool_calls(
        f"{OPEN} response {SEP}answer{CLOSE} response {SEP}",
        _request(),
    )

    assert extracted.tools_called is False
    assert extracted.content == "answer"


def test_streaming_split_markers_do_not_leak():
    parser = KimiK3ToolParser(_dummy_tokenizer())
    request = _request()
    previous_text = ""
    previous_ids: list[int] = []
    messages: list[DeltaMessage] = []
    chunks = [
        OPEN,
        "response",
        f"{SEP}Hi",
        OPEN,
        "tools",
        SEP,
        f'{OPEN}call tool="calc" index="1"{SEP}',
        _arg("x", "number", "1"),
        f"{CLOSE}call",
        SEP,
    ]

    for i, chunk in enumerate(chunks, start=1):
        current_text = previous_text + chunk
        current_ids = previous_ids + [i]
        delta = parser.extract_tool_calls_streaming(
            previous_text=previous_text,
            current_text=current_text,
            delta_text=chunk,
            previous_token_ids=previous_ids,
            current_token_ids=current_ids,
            delta_token_ids=[i],
            request=request,
        )
        if delta is not None:
            messages.append(delta)
        previous_text = current_text
        previous_ids = current_ids

    content = "".join(message.content or "" for message in messages)
    tool_deltas = [
        tool_call for message in messages for tool_call in (message.tool_calls or [])
    ]

    assert content == "Hi"
    assert OPEN not in content
    assert SEP not in content
    assert len(tool_deltas) == 3
    assert tool_deltas[0].function is not None
    assert tool_deltas[0].function.name == "calc"
    assert json.loads(
        "".join(
            delta.function.arguments or ""
            for delta in tool_deltas
            if delta.function is not None
        )
    ) == {"x": 1}


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 16, 31, 128, 4096])
@pytest.mark.parametrize(
    "output",
    [
        _response("answer"),
        "answer" + RESPONSE_CLOSE,
        _response("answer")
        + _tools(
            _call(
                "calc",
                1,
                _arg("text", "string", 'quote " slash \\ newline\n'),
                _arg("bad", "object", "not json"),
            ),
            _call("calc", 2, _arg("x", "number", "2"), _arg("y", "array", "[1]")),
        ),
        _response("answer") + f"{OPEN}{' ' * 32}tools{SEP}" + _call("calc", 1),
        _response("answer")
        + _tools(_call("calc", 1).replace(f"{CLOSE}call", f"{CLOSE}{' ' * 32}call")),
        _response("answer")
        + _tools(
            _call(
                "calc",
                1,
                _arg("text", "string", "value").replace(
                    f"{CLOSE}argument", f"{CLOSE}{' ' * 32}argument"
                ),
            )
        ),
        _response("answer") + _tools(f"{OPEN}call!" + _call("calc", 1)),
        _response("answer")
        + _tools(
            f'{OPEN}call tool="a{CLOSE}call{SEP}b"{SEP}'
            f"{CLOSE}call{SEP}" + _call("calc", 2)
        ),
        _response("answer")
        + _tools(f'{OPEN}call index="1"{SEP}{CLOSE}call{SEP}' + _call("calc", 2)),
    ],
    ids=[
        "response-only",
        "consumed-response-prefix",
        "parallel",
        "spaced-tools",
        "spaced-close",
        "spaced-argument-close",
        "invalid-opener",
        "close-in-attributes",
        "missing-name",
    ],
)
def test_streaming_call_boundaries(output, chunk_size):
    request = _request()
    expected = KimiK3ToolParser(_dummy_tokenizer()).extract_tool_calls(output, request)
    messages = _stream(KimiK3ToolParser(_dummy_tokenizer()), output, chunk_size)

    assert "".join(message.content or "" for message in messages) == "answer"
    assert _streamed_functions(messages) == [
        {"name": call.function.name, "arguments": call.function.arguments}
        for call in expected.tool_calls
    ]


def test_streaming_string_arguments_before_call_closes():
    value = "x" * 4096
    output = (
        f'{OPEN}tools{SEP}{OPEN}call tool="calc" index="1"{SEP}'
        f'{OPEN}argument key="text" type="string"{SEP}{value}'
    )

    messages = _stream(KimiK3ToolParser(_dummy_tokenizer()), output, 11)

    assert _streamed_functions(messages) == [
        {"name": "calc", "arguments": '{"text": "' + value}
    ]


def test_streaming_emits_partial_typed_arguments():
    """Typed arguments stream as they arrive, not once their argument closes.

    A long object value arrives as many small deltas whose concatenation
    equals the non-streaming result; pieces of the value are sent before its
    argument closes.
    """
    request = _request()
    parser = KimiK3ToolParser(_dummy_tokenizer())
    value = 'a"b\\c' * 20
    escaped = json.dumps(value)[1:-1]
    output = (
        f'{OPEN}tools{SEP}{OPEN}call tool="calc" index="1"{SEP}'
        f'{OPEN}argument key="opts" type="object"{SEP}{{"k": {json.dumps(value)}}}'
    )
    pieces = [
        output[: len(output) - 30],
        output[-30:-12],
        output[-12:],
    ]
    messages = []
    previous_text = ""
    for delta_text in pieces:
        current_text = previous_text + delta_text
        message = parser.extract_tool_calls_streaming(
            previous_text, current_text, delta_text, [], [], [], request
        )
        if message is not None:
            messages.append(message)
        previous_text = current_text

    # The first frame covers the argument open and the start of the value:
    # the key and the object opening are on the wire before the value ends.
    first = messages[0].tool_calls[0].function
    assert first is not None
    assert (first.arguments or "").startswith('{"opts": {"k": "')
    # The middle frame streams more of the value while the argument is open.
    middle = messages[1].tool_calls[0].function
    assert middle is not None
    assert middle.arguments
    streamed = "".join(
        call.function.arguments or ""
        for message in messages
        for call in message.tool_calls or []
    )
    assert streamed == '{"opts": {"k": "' + escaped + '"}'


LONG = "The quick brown fox jumps over the lazy dog. " * 70  # ~3,200 characters
NESTED = {
    "summary": LONG,
    "details": {
        "body": LONG + ' with "quotes", a backslash \\ and a\nnewline',
        "tags": ["a", "b", "café"],
    },
    "score": 0.75,
    "ok": True,
    "nothing": None,
}
DEEP = [
    {"id": i, "text": LONG, "flags": [True, False], "meta": {"n": i}} for i in range(12)
]


def _streamed_calls(messages: list[DeltaMessage]) -> dict[int, dict]:
    """Per streamed call: name, concatenated arguments and argument delta sizes.

    The delta that announces a call (it carries the id, name and the opening
    `{`) is not counted in the sizes.
    """
    streamed: dict[int, dict] = {}
    for message in messages:
        for call in message.tool_calls or []:
            assert call.function is not None
            entry = streamed.setdefault(
                call.index, {"name": None, "arguments": "", "sizes": []}
            )
            if call.id is not None:
                entry["name"] = call.function.name
            arguments = call.function.arguments or ""
            if entry["arguments"]:
                entry["sizes"].append(len(arguments))
            entry["arguments"] += arguments
    return streamed


def _non_streamed_args(parser: KimiK3ToolParser, output: str) -> list[str]:
    extracted = parser.extract_tool_calls(output, _request())
    assert extracted.tools_called
    return [call.function.arguments for call in extracted.tool_calls]


@pytest.mark.parametrize("piece", [1, 2, 3, 7, 10**6])
@pytest.mark.parametrize("indent", [None, 2])
@pytest.mark.parametrize("ensure_ascii", [False, True])
def test_json_stream_normalizer_matches_json_dumps(piece, indent, ensure_ascii):
    docs = [
        NESTED,
        DEEP,
        {"k": "v" * 50},
        [],
        12.5,
        {"esc": 'é😀\b\f\n\r\t"\\'},
        "plain",
    ]
    for doc in docs:
        raw = json.dumps(doc, indent=indent, ensure_ascii=ensure_ascii)
        normalizer = _JSONStreamNormalizer()
        pieces: list[str] = []
        for i in range(0, len(raw), piece):
            pieces += normalizer.feed(raw[i : i + piece])
        pieces += normalizer.close()
        assert not normalizer.error
        assert "".join(pieces) == json.dumps(json.loads(raw), ensure_ascii=False)


def test_json_stream_normalizer_pieces_and_held_numbers():
    raw = json.dumps({"text": LONG, "n": 12.5, "e": 1e3}, ensure_ascii=False)
    normalizer = _JSONStreamNormalizer()
    largest = 0
    for i in range(0, len(raw), 4):
        pieces = normalizer.feed(raw[i : i + 4])
        largest = max([largest] + [len(piece) for piece in pieces])
    assert largest <= 4 + 4  # an escaped character doubles, a surrogate pair combines

    normalizer = _JSONStreamNormalizer()
    assert "".join(normalizer.feed('{"n": 12')) == '{"n": '  # 12 may still become 12.5
    assert normalizer.feed(".5") == []  # sent only once complete
    assert normalizer.close() == ["12.5", "}"]


def test_json_stream_normalizer_closes_cut_values_and_flags_non_json():
    for cut in ('{"a": [1, 2', '{"a": "unterminated', '{"a": [1, {"b', '{"a": 1,\n'):
        normalizer = _JSONStreamNormalizer()
        served = "".join(normalizer.feed(cut) + normalizer.close())
        assert not normalizer.error
        assert json.loads(served) is not None

    for bad in ("x", "{x", "12x", '{"a": }', "[1,]", "nul"):
        normalizer = _JSONStreamNormalizer()
        served = normalizer.feed(bad) + normalizer.close()
        assert normalizer.error, bad
        if served:  # anything served before the error stays valid JSON
            json.loads("".join(served))


@pytest.mark.parametrize("chunk_size", [3, 5, 11])
def test_streaming_large_typed_object_argument_arrives_in_small_deltas(chunk_size):
    output = _tools(_call("calc", 1, _arg("query", "object", json.dumps(NESTED))))

    messages = _stream(KimiK3ToolParser(_dummy_tokenizer()), output, chunk_size)
    streamed = _streamed_calls(messages)

    assert (
        streamed[0]["arguments"]
        == _non_streamed_args(KimiK3ToolParser(_dummy_tokenizer()), output)[0]
    )
    # Many small deltas instead of one buffered chunk: every delta stays within
    # the fed text plus the longest key and a little room for escapes.
    sizes = streamed[0]["sizes"]
    assert len(sizes) > len(output) // (chunk_size + 6)
    assert max(sizes) <= chunk_size + max(len(key) for key in NESTED) + 6


def test_streaming_deep_typed_array_argument_arrives_in_small_deltas():
    output = _tools(_call("calc", 1, _arg("rows", "array", json.dumps(DEEP))))

    messages = _stream(KimiK3ToolParser(_dummy_tokenizer()), output, 6)
    streamed = _streamed_calls(messages)

    assert (
        streamed[0]["arguments"]
        == _non_streamed_args(KimiK3ToolParser(_dummy_tokenizer()), output)[0]
    )
    sizes = streamed[0]["sizes"]
    assert len(sizes) > 2000
    assert max(sizes) <= 6 + len("text") + 6


@pytest.mark.parametrize("chunk_size", [1, 4, 9, 23])
def test_streaming_typed_argument_with_escapes_matches_non_streamed(chunk_size):
    doc = {
        "a": {"b": ["x" * 500, {"c": 'quote " backslash \\ é 😀', "d": "\n\t\r\b\f"}]},
        "e": 1.0,
        "f": -0.0,
        "g": 10000000000000000000000,
    }
    output = _tools(
        _call(
            "calc",
            1,
            _arg("data", "object", json.dumps(doc)),
            _arg("s", "string", 'raw " text'),
        )
    )

    messages = _stream(KimiK3ToolParser(_dummy_tokenizer()), output, chunk_size)
    streamed = _streamed_calls(messages)

    assert (
        streamed[0]["arguments"]
        == _non_streamed_args(KimiK3ToolParser(_dummy_tokenizer()), output)[0]
    )


def test_streaming_typed_scalars_match_non_streamed_result():
    output = _tools(
        _call(
            "calc",
            1,
            _arg("n", "number", "12.5"),
            _arg("i", "number", "-3"),
            _arg("b", "boolean", "true"),
            _arg("z", "null", "null"),
            _arg("l", "array", "[1, 2, 3]"),
            _arg("o", "object", "{}"),
            _arg("e", "object", ""),
            _arg("bad", "number", "twelve"),
            _arg("alsobad", "array", "not json"),
        )
    )

    messages = _stream(KimiK3ToolParser(_dummy_tokenizer()), output, 3)
    streamed = _streamed_calls(messages)

    assert (
        streamed[0]["arguments"]
        == _non_streamed_args(KimiK3ToolParser(_dummy_tokenizer()), output)[0]
    )
    assert json.loads(streamed[0]["arguments"]) == {
        "n": 12.5,
        "i": -3,
        "b": True,
        "z": None,
        "l": [1, 2, 3],
        "o": {},
        "e": "",
        "bad": "twelve",
        "alsobad": "not json",
    }


def test_streaming_number_argument_is_sent_once_complete():
    output = _tools(_call("calc", 1, _arg("v", "number", "12.5")))
    request = _request()

    def streamed_so_far(stop: int) -> str:
        parser = KimiK3ToolParser(_dummy_tokenizer())
        arguments = ""
        previous_text = ""
        for end in range(1, stop + 1):
            current_text = output[:end]
            delta_text = current_text[len(previous_text) :]
            message = parser.extract_tool_calls_streaming(
                previous_text, current_text, delta_text, [], [], [], request
            )
            if message is not None:
                for call in message.tool_calls or []:
                    function = call.function
                    if function is not None:
                        arguments += function.arguments or ""
            previous_text = current_text
        return arguments

    # "12" alone may still become "12.5": only the announcement is on the wire.
    at_digits = output.index("12.5") + 2
    assert streamed_so_far(at_digits) == "{"
    # The key travels with the first piece of the value: the complete number.
    at_closed = output.index("12.5") + 4 + len(f"{CLOSE}argument{SEP}")
    assert streamed_so_far(at_closed) == '{"v": 12.5'


@pytest.mark.parametrize("chunk_size", [1, 3, 8, 17, 10**6])
def test_streaming_string_arguments_still_stream_as_they_arrive(chunk_size):
    flat = 'plain "quoted" back\\slash \n newline é ' * 400
    output = _tools(
        _call(
            "calc", 1, _arg("text", "string", flat), _arg("unit", "string", "celsius")
        ),
        _call("calc", 2, _arg("text", "string", "second call")),
    )

    messages = _stream(KimiK3ToolParser(_dummy_tokenizer()), output, chunk_size)
    streamed = _streamed_calls(messages)
    expected = _non_streamed_args(KimiK3ToolParser(_dummy_tokenizer()), output)

    assert streamed[0]["arguments"] == expected[0]
    assert streamed[1]["arguments"] == expected[1]
    # No delta is longer than the text that produced it, plus escapes and the
    # key preamble of the first one.
    assert max(streamed[0]["sizes"], default=0) <= 2 * chunk_size + 16


def test_streaming_multiple_calls_with_mixed_arguments_match_non_streamed():
    doc = {"filters": {"tags": ["a", "b"], "limit": 10}, "mode": "fast"}
    output = _tools(
        _call(
            "calc", 1, _arg("opts", "object", json.dumps(doc)), _arg("q", "string", "h")
        ),
        _call("calc", 2, _arg("rows", "array", json.dumps(DEEP[:3]))),
        _call("calc", 3, _arg("q", "string", "x")),
    )
    expected = _non_streamed_args(KimiK3ToolParser(_dummy_tokenizer()), output)

    for chunk_size in (2, 5, 13):
        messages = _stream(KimiK3ToolParser(_dummy_tokenizer()), output, chunk_size)
        streamed = _streamed_calls(messages)
        assert [streamed[i]["name"] for i in range(3)] == ["calc", "calc", "calc"]
        for i in range(3):
            assert streamed[i]["arguments"] == expected[i], (i, chunk_size)


def test_streaming_typed_value_cut_short_closes_as_valid_json():
    value = '{"a": [1, 2, {"b": "text'
    cut_by_call = (
        f'{OPEN}tools{SEP}{OPEN}call tool="calc" index="1"{SEP}'
        f'{OPEN}argument key="opts" type="object"{SEP}{value}'
        f"{CLOSE}call{SEP}{CLOSE}tools{SEP}"
    )
    cut_by_channel = (
        f'{OPEN}tools{SEP}{OPEN}call tool="calc" index="1"{SEP}'
        f'{OPEN}argument key="opts" type="object"{SEP}{value}'
        f"{CLOSE}tools{SEP}"
    )
    for output in (cut_by_call, cut_by_channel):
        messages = _stream(KimiK3ToolParser(_dummy_tokenizer()), output, 4)
        streamed = _streamed_calls(messages)
        # Open arrays and objects are closed so what streamed stays valid JSON.
        assert json.loads(streamed[0]["arguments"]) == {
            "opts": {"a": [1, 2, {"b": "text"}]}
        }
    # A typed value nothing was sent of is dropped, like the non-streaming
    # path (see test_streaming_unclosed_argument_respects_call_boundary).


def test_streaming_malformed_typed_value_after_partial_stream():
    """A typed value that is invalid JSON with a valid JSON start.

    `{` streams its start and only turns out invalid at the argument close,
    when the streamed text cannot be retracted: it is closed as valid JSON.
    The non-streaming path sends such a value as a string instead.
    """
    output = _tools(_call("calc", 1, _arg("bad", "object", "{")))

    messages = _stream(KimiK3ToolParser(_dummy_tokenizer()), output, 4)
    streamed = _streamed_calls(messages)

    assert streamed[0]["arguments"] == '{"bad": {}}'


@pytest.mark.parametrize("value_type", ["string", "number"])
def test_streaming_unclosed_argument_respects_call_boundary(value_type):
    value = "unterminated" if value_type == "string" else "1"
    output = _tools(
        f'{OPEN}call tool="calc" index="1"{SEP}'
        f'{OPEN}argument key="value" type="{value_type}"{SEP}{value}'
        f"{CLOSE}call{SEP}",
        _call("calc", 2, _arg("x", "number", "2")),
    )
    split_close = len(output.split(f"{CLOSE}call{SEP}", 1)[0]) + len(CLOSE)
    chunks = [
        output[:split_close],
        output[split_close : split_close + len("call")],
        output[split_close + len("call") :],
    ]
    request = _request()
    parser = KimiK3ToolParser(_dummy_tokenizer())
    previous_text = ""
    messages = []
    for delta_text in chunks:
        current_text = previous_text + delta_text
        message = parser.extract_tool_calls_streaming(
            previous_text, current_text, delta_text, [], [], [], request
        )
        if message is not None:
            messages.append(message)
        previous_text = current_text

    expected = KimiK3ToolParser(_dummy_tokenizer()).extract_tool_calls(output, request)
    streamed = _streamed_functions(messages)
    assert [call["name"] for call in streamed] == ["calc", "calc"]
    assert [call.function.name for call in expected.tool_calls] == ["calc", "calc"]
    assert streamed[1]["arguments"] == expected.tool_calls[1].function.arguments
    if value_type == "string":
        # String text is streamed before its closing marker arrives.
        assert json.loads(streamed[0]["arguments"]) == {"value": value}
    else:
        assert streamed[0]["arguments"] == expected.tool_calls[0].function.arguments


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 4096])
def test_streaming_stops_at_tools_close(chunk_size):
    output = (
        _response("answer")
        + f'{OPEN}tools{SEP}{OPEN}call tool="calc" index="1"{SEP}'
        + f'{OPEN}argument key="text" type="string"{SEP}partial'
        + f"{CLOSE}tools{SEP}"
        + _call("calc", 2, _arg("x", "number", "2"))
    )

    messages = _stream(KimiK3ToolParser(_dummy_tokenizer()), output, chunk_size)
    streamed = _streamed_functions(messages)

    assert streamed == [{"name": "calc", "arguments": '{"text": "partial"}'}]
    assert all(OPEN not in call["arguments"] for call in streamed)
    assert all(CLOSE not in call["arguments"] for call in streamed)


@pytest.mark.parametrize("chunk_size", [1, 7, 4096])
def test_duplicate_argument_keys_keep_first_value(chunk_size):
    output = _tools(
        _call(
            "calc",
            1,
            _arg("text", "string", "first"),
            _arg("text", "object", '{"nested": true}'),
            _arg("x", "number", "3"),
            _arg("x", "number", "4"),
        ),
        _call("calc", 2, _arg("text", "string", "second call")),
    )
    expected = ['{"text": "first", "x": 3}', '{"text": "second call"}']

    parser = KimiK3ToolParser(_dummy_tokenizer())
    streamed = _streamed_functions(_stream(parser, output, chunk_size))
    assert [call["arguments"] for call in streamed] == expected

    parsed = parser.extract_tool_calls(output, _request())
    assert [call.function.arguments for call in parsed.tool_calls] == expected


@pytest.mark.parametrize("chunk_size", [1, 4096])
@pytest.mark.parametrize("close", ["call", "tools"])
def test_unclosed_duplicate_argument_keeps_json_valid(chunk_size, close):
    output = (
        f'{OPEN}tools{SEP}{OPEN}call tool="calc" index="1"{SEP}'
        + _arg("text", "string", "first")
        + f'{OPEN}argument key="text" type="string"{SEP}discarded'
        + f"{CLOSE}{close}{SEP}"
    )

    parser = KimiK3ToolParser(_dummy_tokenizer())
    streamed = _streamed_functions(_stream(parser, output, chunk_size))
    assert streamed == [{"name": "calc", "arguments": '{"text": "first"}'}]


def test_chat_stream_processor_streams_kimi_k3_tool_arguments():
    request = _request().model_copy(
        update={"chat_template_kwargs": {"thinking": False}}
    )
    parser = KimiK3DelegatingParser(
        _dummy_tokenizer(), chat_template_kwargs={"thinking": False}
    )
    processor = ChatStreamProcessor(
        request,
        parser,
        enable_auto_tools=True,
        parser_cls=KimiK3DelegatingParser,
    )
    chunks = [
        RESPONSE_CLOSE,
        f'{OPEN}tools{SEP}{OPEN}call tool="calc" index="1"{SEP}',
        f'{OPEN}argument key="code" type="string"{SEP}print(',
        '"hi")',
        f"{CLOSE}argument{SEP}"
        + _arg("code", "string", "discarded")
        + f"{CLOSE}call{SEP}{CLOSE}tools{SEP}",
    ]
    messages = []
    finish_reason = None
    for index, chunk in enumerate(chunks, start=1):
        delta, finish_reason = processor.step(
            chunk,
            [index],
            "stop" if index == len(chunks) else None,
            [0],
        )
        if delta is not None:
            messages.append(delta)

    assert [
        call.function.arguments
        for message in messages
        for call in message.tool_calls or []
        if call.function is not None
    ] == ["{", '"code": "print(', '\\"hi\\")', '"}']
    assert json.loads(_streamed_functions(messages)[0]["arguments"]) == {
        "code": 'print("hi")'
    }
    assert finish_reason == "tool_calls"


def test_tool_call_ids_are_unique_across_messages():
    output = _tools(_call("calc", 1))

    first = KimiK3ToolParser(_dummy_tokenizer()).extract_tool_calls(output, _request())
    second = KimiK3ToolParser(_dummy_tokenizer()).extract_tool_calls(output, _request())

    assert first.tool_calls[0].id != second.tool_calls[0].id


def test_streaming_consumed_response_prefix_no_call_keeps_content():
    parser = KimiK3ToolParser(_dummy_tokenizer())
    request = _request()
    previous_text = ""
    previous_ids: list[int] = []
    messages: list[DeltaMessage] = []
    chunks = ["O", "K", CLOSE, f"response{SEP}"]

    for i, chunk in enumerate(chunks, start=1):
        current_text = previous_text + chunk
        current_ids = previous_ids + [i]
        delta = parser.extract_tool_calls_streaming(
            previous_text=previous_text,
            current_text=current_text,
            delta_text=chunk,
            previous_token_ids=previous_ids,
            current_token_ids=current_ids,
            delta_token_ids=[i],
            request=request,
        )
        if delta is not None:
            messages.append(delta)
        previous_text = current_text
        previous_ids = current_ids

    assert "".join(message.content or "" for message in messages) == "OK"
    assert all(CLOSE not in (message.content or "") for message in messages)


def test_delegating_parser_tool_choice_none_strips_xtml_and_suppresses_calls():
    parser = KimiK3DelegatingParser(
        _dummy_tokenizer(), chat_template_kwargs={"thinking": False}
    )
    request = _request().model_copy(
        update={
            "tool_choice": "none",
            "chat_template_kwargs": {"thinking": False},
        }
    )
    messages: list[DeltaMessage] = []
    chunks = [
        OPEN,
        "response",
        f"{SEP}answer",
        RESPONSE_CLOSE,
        _tools(_call("calc", 1, _arg("x", "number", "1"))),
    ]

    for index, chunk in enumerate(chunks, start=1):
        delta = parser.parse_delta(
            delta_text=chunk,
            delta_token_ids=[index],
            request=request,
            prompt_token_ids=[1],
            finished=index == len(chunks),
        )
        if delta is not None:
            messages.append(delta)

    content = "".join(message.content or "" for message in messages)
    assert content == "answer"
    assert OPEN not in content
    assert CLOSE not in content
    assert SEP not in content
    assert all(not message.tool_calls for message in messages)


@pytest.mark.parametrize(
    "req",
    [
        _request(),
        _responses_request(),
    ],
)
def test_adjust_request_keeps_xtml_markers_contiguous(req):
    parser = KimiK3ToolParser(_dummy_tokenizer())

    adjusted = parser.adjust_request(req)

    assert adjusted.skip_special_tokens is False
    assert adjusted.spaces_between_special_tokens is False
    assert KimiK3ToolParser.supports_required_and_named is False


def test_adjust_request_required_uses_xtml_parser_not_json_guidance():
    parser = KimiK3ToolParser(_dummy_tokenizer())
    request = _request().model_copy(update={"tool_choice": "required"})

    adjusted = parser.adjust_request(request)

    assert adjusted.structured_outputs is None
    assert adjusted.skip_special_tokens is False
    assert adjusted.spaces_between_special_tokens is False


@pytest.mark.parametrize(
    "tool_request",
    [
        _named_request(),
        _responses_request(
            tool_choice={"type": "function", "name": "calc"},
        ),
    ],
)
def test_adjust_request_rejects_named_tool_choice(tool_request):
    parser = KimiK3ToolParser(_dummy_tokenizer())

    with pytest.raises(VLLMValidationError) as exc_info:
        parser.adjust_request(tool_request)

    assert exc_info.value.parameter == "tool_choice"
    assert "requires strict tool calling" in str(exc_info.value)


def test_responses_chat_params_carries_tool_choice_metadata():
    request = _responses_request(tool_choice="required")

    chat_params = request.build_chat_params()

    assert chat_params.tool_choice == "required"


def test_responses_chat_params_keeps_template_tool_choice_when_api_auto():
    request = _responses_request().model_copy(
        update={"chat_template_kwargs": {"tool_choice": "required"}}
    )

    chat_params = request.build_chat_params()

    assert chat_params.chat_template_kwargs is not None
    assert chat_params.chat_template_kwargs["tool_choice"] == "required"
    assert chat_params.tool_choice == "auto"


def test_responses_required_tool_choice_uses_xtml_parser():
    parser = KimiK3DelegatingParser(
        _dummy_tokenizer(), chat_template_kwargs={"thinking": False}
    )
    request = _responses_request(tool_choice="required").model_copy(
        update={"chat_template_kwargs": {"thinking": False}}
    )
    output = RESPONSE_CLOSE + _tools(_call("calc", 1, _arg("x", "number", "1")))

    reasoning, content, tool_calls = parser.parse(
        output, request, enable_auto_tools=True, model_output_token_ids=[]
    )
    response_outputs = build_response_output_items(
        reasoning=reasoning,
        content=content,
        tool_calls=tool_calls,
        tools=request.tools,
    )

    assert len(response_outputs) == 1
    tool_call = response_outputs[0]
    assert tool_call.type == "function_call"
    assert tool_call.name == "calc"
    assert json.loads(tool_call.arguments) == {"x": 1}


def test_responses_named_tool_choice_uses_xtml_parser():
    parser = KimiK3DelegatingParser(
        _dummy_tokenizer(), chat_template_kwargs={"thinking": False}
    )
    request = _responses_request(
        tool_choice={"type": "function", "name": "calc"}
    ).model_copy(update={"chat_template_kwargs": {"thinking": False}})
    output = RESPONSE_CLOSE + _tools(_call("calc", 1, _arg("x", "number", "1")))

    reasoning, content, tool_calls = parser.parse(
        output, request, enable_auto_tools=True, model_output_token_ids=[]
    )
    response_outputs = build_response_output_items(
        reasoning=reasoning,
        content=content,
        tool_calls=tool_calls,
        tools=request.tools,
    )

    assert len(response_outputs) == 1
    tool_call = response_outputs[0]
    assert tool_call.type == "function_call"
    assert tool_call.name == "calc"
    assert json.loads(tool_call.arguments) == {"x": 1}


def test_chat_params_carries_tool_choice_metadata():
    request = _request().model_copy(update={"tool_choice": "required"})

    chat_params = request.build_chat_params()

    assert chat_params.tool_choice == "required"


def test_chat_params_carries_response_format_metadata():
    request = ChatCompletionRequest(
        model="test-model",
        messages=[],
        response_format={"type": "json_object"},
    )

    chat_params = request.build_chat_params()

    assert chat_params.response_format is request.response_format
    assert chat_params.tool_choice is None


def test_chat_params_keeps_template_tool_choice_when_api_auto():
    request = _request().model_copy(
        update={
            "tool_choice": "auto",
            "chat_template_kwargs": {"tool_choice": "required"},
        }
    )

    chat_params = request.build_chat_params()

    assert chat_params.chat_template_kwargs is not None
    assert chat_params.chat_template_kwargs["tool_choice"] == "required"
    assert chat_params.tool_choice == "auto"
