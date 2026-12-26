import pytest
import chonkie
from chonkie import (
    Chunk,
    CodeChunk,
    CodeChunker,
    LanguageSpec,
    RecursiveChunker,
    RecursiveLevel,
    SentenceChunker,
    TokenChunker,
    Tokenizer,
)

SAMPLES = [
    "",
    "   \n\t  ",
    "Hello, world!",
    "Dr. Smith paid $3.14 for 2.5 kg of apples. Then he said \"Wow!\" and left.\n\nNext paragraph here.",
    "こんにちは世界。今日はいい天気ですね！本当ですか？はい、そうです。🎉🚀🦀 café naïve résumé",
    "x" * 200,
    (
        "import os\n\n"
        "class Greeter:\n"
        "    '''Greets people 🌍.'''\n"
        "    def hello(self, name: str) -> str:\n"
        "        return f'Hello, {name}! 👋'\n\n"
        "    def bye(self, name: str) -> str:\n"
        "        return f'Bye, {name}! 🚀'\n"
    ),
]


def assert_five_rules(chunker, tok: Tokenizer, text: str, chunk_size: int, overlap: bool = False):
    chunks = chunker.chunk(text)
    if text == "":
        assert chunks == []
        return

    assert len(chunks) > 0
    for c in chunks:
        assert isinstance(c, Chunk)
        # Rule 2: exact Python Unicode codepoint offsets
        assert 0 <= c.start_index < c.end_index <= len(text)
        assert text[c.start_index : c.end_index] == c.text
        assert c.start == c.start_index
        assert c.end == c.end_index
        assert len(c) == len(c.text)
        # Rule 3: exact token count and within budget
        assert c.token_count == tok.count(c.text)
        assert c.token_count <= chunk_size

    if not overlap:
        # Rule 1 & 5: exact reconstruction & contiguous indices
        assert "".join(c.text for c in chunks) == text
        assert chunks[0].start_index == 0
        assert chunks[-1].end_index == len(text)
        for a, b in zip(chunks, chunks[1:]):
            assert a.end_index == b.start_index
    else:
        assert chunks[0].start_index == 0
        assert chunks[-1].end_index == len(text)
        for a, b in zip(chunks, chunks[1:]):
            assert b.start_index > a.start_index
            assert b.start_index <= a.end_index

    # Rule 4: deterministic
    assert chunker.chunk(text) == chunks


@pytest.mark.parametrize("text", SAMPLES)
@pytest.mark.parametrize("chunk_size", [8, 32, 128])
def test_all_four_chunkers_five_rules_characters(text: str, chunk_size: int):
    tok = Tokenizer.characters()
    for chunker in [
        TokenChunker(tok, chunk_size=chunk_size),
        SentenceChunker(tok, chunk_size=chunk_size),
        RecursiveChunker(tok, chunk_size=chunk_size),
        CodeChunker(tok, chunk_size=chunk_size),
    ]:
        assert_five_rules(chunker, tok, text, chunk_size, overlap=False)


@pytest.mark.parametrize("text", SAMPLES)
@pytest.mark.parametrize("overlap", [4, 0.25])
def test_overlap_chunkers_five_rules(text: str, overlap):
    tok = Tokenizer.characters()
    chunk_size = 24
    for chunker in [
        TokenChunker(tok, chunk_size=chunk_size, chunk_overlap=overlap),
        SentenceChunker(tok, chunk_size=chunk_size, chunk_overlap=overlap),
        CodeChunker(tok, chunk_size=chunk_size, chunk_overlap=overlap),
    ]:
        assert_five_rules(chunker, tok, text, chunk_size, overlap=True)


def test_unicode_codepoint_offsets_exact():
    text = "🦀🔥こんにちは世界！🎉 café naïve"
    tok = Tokenizer.characters()
    for chunker in [
        TokenChunker("characters", chunk_size=4),
        TokenChunker("characters", chunk_size=5, chunk_overlap=2),
        SentenceChunker("characters", chunk_size=6),
        RecursiveChunker("characters", chunk_size=6),
        CodeChunker("characters", chunk_size=6),
    ]:
        chunks = chunker(text)
        for c in chunks:
            assert text[c.start_index : c.end_index] == c.text


def test_callable_single_and_batch():
    chunker = SentenceChunker("characters", chunk_size=30)
    single = chunker("First sentence. Second sentence.")
    assert isinstance(single, list)
    assert all(isinstance(c, Chunk) for c in single)

    batch = chunker(["Hello world.", "Foo bar. Baz qux."])
    assert len(batch) == 2
    assert batch[0] == chunker.chunk("Hello world.")
    assert batch[1] == chunker.chunk("Foo bar. Baz qux.")


def test_recursive_custom_levels():
    levels = [
        RecursiveLevel(["\n\n"], include="prev"),
        RecursiveLevel(["|"], include="next"),
    ]
    chunker = RecursiveChunker("characters", chunk_size=12, levels=levels)
    text = "alpha|beta|gamma\n\ndelta|epsilon"
    chunks = chunker(text)
    assert "".join(c.text for c in chunks) == text
    assert all(text[c.start_index : c.end_index] == c.text for c in chunks)


def test_sentence_custom_delimiters():
    chunker = SentenceChunker(
        "characters",
        chunk_size=15,
        delimiters=[";"],
        include_delim="next",
    )
    text = "first part;second part;third part"
    chunks = chunker(text)
    assert "".join(c.text for c in chunks) == text
    assert chunks[1].text.startswith(";")


def test_code_chunker_context_and_custom_spec():
    py_code = (
        "class Engine:\n"
        "    def start(self):\n"
        "        return 'started'\n\n"
        "    def stop(self):\n"
        "        return 'stopped'\n"
    )
    chunker = CodeChunker("characters", chunk_size=55, language="python")
    chunks = chunker.chunk_with_context(py_code)
    assert len(chunks) >= 2
    assert all(isinstance(c, CodeChunk) for c in chunks)
    assert "".join(c.text for c in chunks) == py_code
    assert any("class Engine:" in c.context for c in chunks)

    zig_spec = LanguageSpec.brace(
        "zig",
        line_comments=["//"],
        string_quotes="\"'",
        import_prefixes=["const std = @import"],
    )
    zig_code = "fn add(a: i32, b: i32) i32 {\n    return a + b;\n}\n\nfn sub(a: i32, b: i32) i32 {\n    return a - b;\n}\n"
    zig_chunker = CodeChunker("characters", chunk_size=60, spec=zig_spec)
    zig_chunks = zig_chunker(zig_code)
    assert "".join(c.text for c in zig_chunks) == zig_code


def test_tokenizer_count_and_errors():
    tok = Tokenizer.characters()
    assert tok.count("hello 🦀") == 7
    assert tok.count_batch(["a", "bc", "🦀🔥"]) == [1, 2, 2]
    assert chonkie.__version__

    with pytest.raises(ValueError):
        TokenChunker("characters", chunk_size=0).chunk("hi")

    with pytest.raises(ValueError):
        TokenChunker("characters", chunk_size=10, chunk_overlap=10).chunk("hi")

    with pytest.raises(ValueError):
        CodeChunker("characters", language="cobol99")

    with pytest.raises(TypeError):
        TokenChunker("characters")(123)  # type: ignore[arg-type]
