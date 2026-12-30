"use strict";

const { existsSync } = require("node:fs");
const { join } = require("node:path");

function platformTag() {
  const { platform, arch } = process;
  if (platform === "darwin" && arch === "arm64") return "darwin-arm64";
  if (platform === "darwin" && arch === "x64") return "darwin-x64";
  if (platform === "linux" && arch === "x64") return "linux-x64-gnu";
  if (platform === "linux" && arch === "arm64") return "linux-arm64-gnu";
  if (platform === "win32" && arch === "x64") return "win32-x64-msvc";
  return `${platform}-${arch}`;
}

function loadNative() {
  const localBuild = join(__dirname, "chonkie.node");
  if (existsSync(localBuild)) {
    return require(localBuild);
  }
  const tag = platformTag();
  const prebuilt = join(__dirname, "prebuilds", `chonkie.${tag}.node`);
  if (existsSync(prebuilt)) {
    return require(prebuilt);
  }
  throw new Error(
    `No native chonkie binary found for ${tag}. Checked ${localBuild} and ${prebuilt}.`,
  );
}

const native = loadNative();

const {
  Tokenizer,
  TokenChunker,
  SentenceChunker,
  RecursiveChunker,
  CodeChunker,
  Visualizer,
  version,
} = native;

module.exports = {
  Tokenizer,
  TokenChunker,
  SentenceChunker,
  RecursiveChunker,
  CodeChunker,
  Visualizer,
  version,
};
