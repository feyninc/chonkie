import assert from "node:assert/strict";
import { createRequire } from "node:module";
import test from "node:test";
import {
  CodeChunker,
  RecursiveChunker,
  SentenceChunker,
  TokenChunker,
  Tokenizer,
  Visualizer,
  version,
} from "../index.mjs";

const require = createRequire(import.meta.url);
const cjs = require("../index.js");

const SAMPLES = [
  "",
  "   \n\t  ",
  "Hello, world!",
  'Dr. Smith paid $3.14 for 2.5 kg of apples. Then he said "Wow!" and left.\n\nNext paragraph here.',
  "こんにちは世界。今日はいい天気ですね！本当ですか？はい、そうです。🎉🚀🦀 café naïve résumé",
  "x".repeat(200),
  [
    "import os",
    "",
    "class Greeter:",
    "    '''Greets people 🌍.'''",
    "    def hello(self, name: str) -> str:",
    "        return f'Hello, {name}! 👋'",
    "",
    "    def bye(self, name: str) -> str:",
    "        return f'Bye, {name}! 🚀'",
    "",
  ].join("\n"),
];

function assertFiveRules(chunker, tok, text, chunkSize, overlap = false) {
  const chunks = chunker.chunk(text);
  if (text === "") {
    assert.deepEqual(chunks, []);
    return;
  }
  assert.ok(chunks.length > 0);
  for (const c of chunks) {
    // Rule 2: exact JavaScript UTF-16 code unit offsets (including surrogate pairs!)
    assert.ok(c.startIndex >= 0 && c.startIndex < c.endIndex && c.endIndex <= text.length);
    assert.equal(text.slice(c.startIndex, c.endIndex), c.text);
    // Rule 3: exact token count and within budget
    assert.equal(c.tokenCount, tok.count(c.text));
    assert.ok(c.tokenCount <= chunkSize);
  }

  if (!overlap) {
    // Rule 1 & 5: exact reconstruction & contiguous indices
    assert.equal(chunks.map((c) => c.text).join(""), text);
    assert.equal(chunks[0].startIndex, 0);
    assert.equal(chunks[chunks.length - 1].endIndex, text.length);
    for (let i = 0; i + 1 < chunks.length; i++) {
      assert.equal(chunks[i].endIndex, chunks[i + 1].startIndex);
    }
  } else {
    assert.equal(chunks[0].startIndex, 0);
    assert.equal(chunks[chunks.length - 1].endIndex, text.length);
    for (let i = 0; i + 1 < chunks.length; i++) {
      assert.ok(chunks[i + 1].startIndex > chunks[i].startIndex);
      assert.ok(chunks[i + 1].startIndex <= chunks[i].endIndex);
    }
  }

  // Rule 4: deterministic
  assert.deepEqual(chunker.chunk(text), chunks);
}

test("all four chunkers satisfy the 5 correctness rules", () => {
  const tok = Tokenizer.characters();
  for (const chunkSize of [8, 32, 128]) {
    const chunkers = [
      new TokenChunker({ tokenizer: tok, chunkSize }),
      new SentenceChunker({ tokenizer: tok, chunkSize }),
      new RecursiveChunker({ tokenizer: tok, chunkSize }),
      new CodeChunker({ tokenizer: tok, chunkSize }),
    ];
    for (const text of SAMPLES) {
      for (const chunker of chunkers) {
        assertFiveRules(chunker, tok, text, chunkSize, false);
      }
    }
  }
});

test("overlap chunkers satisfy bounds, coverage, and UTF-16 offsets", () => {
  const tok = Tokenizer.characters();
  const chunkSize = 24;
  for (const chunkOverlap of [4, 0.25]) {
    const chunkers = [
      new TokenChunker({ tokenizer: tok, chunkSize, chunkOverlap }),
      new SentenceChunker({ tokenizer: tok, chunkSize, chunkOverlap }),
      new CodeChunker({ tokenizer: tok, chunkSize, chunkOverlap }),
    ];
    for (const text of SAMPLES) {
      for (const chunker of chunkers) {
        assertFiveRules(chunker, tok, text, chunkSize, true);
      }
    }
  }
});

test("UTF-16 surrogate pair offsets slice emoji + CJK strings exactly", () => {
  const text = "🦀🔥こんにちは世界！🎉 café naïve";
  const chunkers = [
    new TokenChunker({ tokenizer: "characters", chunkSize: 4 }),
    new TokenChunker({ tokenizer: "characters", chunkSize: 5, chunkOverlap: 2 }),
    new SentenceChunker({ tokenizer: "characters", chunkSize: 6 }),
    new RecursiveChunker({ tokenizer: "characters", chunkSize: 6 }),
    new CodeChunker({ tokenizer: "characters", chunkSize: 6 }),
  ];
  for (const chunker of chunkers) {
    const chunks = chunker.chunk(text);
    for (const c of chunks) {
      assert.equal(text.slice(c.startIndex, c.endIndex), c.text);
    }
  }
});

test("batch chunking, custom levels, custom delimiters, and code context", () => {
  const sc = new SentenceChunker({
    tokenizer: "characters",
    chunkSize: 15,
    delimiters: [";"],
    includeDelim: "next",
  });
  const sChunks = sc.chunk("first part;second part;third part");
  assert.equal(sChunks.map((c) => c.text).join(""), "first part;second part;third part");
  assert.ok(sChunks[1].text.startsWith(";"));

  const batch = sc.chunkBatch(["a;b", "c;d"]);
  assert.equal(batch.length, 2);

  const rc = new RecursiveChunker({
    tokenizer: "characters",
    chunkSize: 12,
    levels: [
      { delimiters: ["\n\n"], include: "prev" },
      { delimiters: ["|"], include: "next" },
    ],
  });
  const rText = "alpha|beta|gamma\n\ndelta|epsilon";
  const rChunks = rc.chunk(rText);
  assert.equal(rChunks.map((c) => c.text).join(""), rText);

  const tsCode = [
    "class Engine {",
    "  start(): string {",
    "    return 'started';",
    "  }",
    "",
    "  stop(): string {",
    "    return 'stopped';",
    "  }",
    "}",
    "",
  ].join("\n");
  const cc = new CodeChunker({
    tokenizer: "characters",
    chunkSize: 55,
    language: "typescript",
  });
  const ctxChunks = cc.chunkWithContext(tsCode);
  assert.ok(ctxChunks.length >= 2);
  assert.equal(ctxChunks.map((c) => c.text).join(""), tsCode);
  assert.ok(ctxChunks.some((c) => c.context.includes("class Engine {")));

  const zig = new CodeChunker({
    tokenizer: "characters",
    chunkSize: 60,
    spec: {
      name: "zig",
      kind: "brace",
      lineComments: ["//"],
      stringQuotes: "\"'",
      importPrefixes: ["const std = @import"],
    },
  });
  const zigCode = "fn add(a: i32, b: i32) i32 {\n    return a + b;\n}\n\nfn sub(a: i32, b: i32) i32 {\n    return a - b;\n}\n";
  assert.equal(zig.chunk(zigCode).map((c) => c.text).join(""), zigCode);
});

test("tokenizer counts, version, and invalid config errors", () => {
  const tok = Tokenizer.characters();
  assert.equal(tok.count("hello 🦀"), 7);
  assert.deepEqual(tok.countBatch(["a", "bc", "🦀🔥"]), [1, 2, 2]);
  assert.ok(version().length > 0);

  assert.throws(() => new TokenChunker({ tokenizer: "characters", chunkSize: 0 }).chunk("hi"));
  assert.throws(() =>
    new TokenChunker({ tokenizer: "characters", chunkSize: 10, chunkOverlap: 10 }).chunk("hi"),
  );
  assert.throws(() => new CodeChunker({ tokenizer: "characters", language: "cobol99" }));
});

test("ESM and CJS exports, CodeChunk line numbers, and Visualizer", () => {
  assert.equal(cjs.version(), version());
  assert.equal(typeof cjs.Visualizer, "function");

  const src = "def first():\n    return 1\n\ndef second():\n    return 2\n";
  const cc = new CodeChunker({ tokenizer: "characters", chunkSize: 30, language: "python" });
  const chunks = cc.chunkWithContext(src);
  assert.equal(chunks.length, 2);
  assert.equal(chunks[0].startLine, 1);
  assert.equal(chunks[0].endLine, 3);
  assert.equal(chunks[1].startLine, 4);
  assert.equal(chunks[1].endLine, 5);

  const viz = new Visualizer({ theme: "pastel" });
  const ansi = viz.renderAnsi(chunks, src);
  assert.ok(ansi.includes("\x1b[38;2;"));
  assert.ok(ansi.includes("def first():"));

  const html = viz.renderHtml(chunks, src, "JS <Demo>");
  assert.ok(html.includes("<title>JS &lt;Demo&gt;</title>"));
  assert.ok(html.includes("def second():"));

  // UTF-16 surrogate pairs + overlap reconstruction without fullText
  const u = "🦀 café naïve こんにちは世界!";
  const ov = new TokenChunker({ tokenizer: "characters", chunkSize: 8, chunkOverlap: 3 }).chunk(u);
  const darkHtml = new Visualizer({ colors: ["#ff0000", "#00ff00"], dark: true }).renderHtml(ov);
  assert.ok(darkHtml.includes("(Overlap)"));
  assert.ok(darkHtml.includes("🦀"));
});
