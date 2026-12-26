import { execFileSync } from "node:child_process";
import { copyFileSync, existsSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const pkgDir = resolve(here, "..");
const repoRoot = resolve(pkgDir, "..", "..");

execFileSync("cargo", ["build", "--release", "-p", "chonkie-js"], {
  cwd: repoRoot,
  stdio: "inherit",
});

const libName =
  process.platform === "darwin"
    ? "libchonkie_js.dylib"
    : process.platform === "win32"
      ? "chonkie_js.dll"
      : "libchonkie_js.so";

const src = join(repoRoot, "target", "release", libName);
if (!existsSync(src)) {
  throw new Error(`Expected built library at ${src}`);
}
copyFileSync(src, join(pkgDir, "chonkie.node"));
