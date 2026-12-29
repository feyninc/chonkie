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

const localBuild = join(__dirname, "chonkie.node");
if (existsSync(localBuild)) {
  module.exports = require(localBuild);
} else {
  const tag = platformTag();
  const prebuilt = join(__dirname, "prebuilds", `chonkie.${tag}.node`);
  if (existsSync(prebuilt)) {
    module.exports = require(prebuilt);
  } else {
    throw new Error(
      `No native chonkie binary found for ${tag}. Checked ${localBuild} and ${prebuilt}.`,
    );
  }
}
