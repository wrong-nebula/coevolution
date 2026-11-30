/**
 * Centralized portable path & optional external-plugin resolver for Co-Evolution Node scripts.
 * Zero hardcoded user paths — everything resolves from env vars, REPO_ROOT, or $HOME/conductor.
 */
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

export const COEVO_DIR = path.dirname(fileURLToPath(import.meta.url));
export const REPO_ROOT = path.resolve(COEVO_DIR, '..');

export function resolveConductorDir() {
  return process.env.CONDUCTOR_DIR
    ? path.resolve(process.env.CONDUCTOR_DIR)
    : path.join(os.homedir(), 'conductor');
}

export function resolvePython() {
  if (process.env.COEVOLUTION_PYTHON && fs.existsSync(process.env.COEVOLUTION_PYTHON)) {
    return process.env.COEVOLUTION_PYTHON;
  }
  const localVenv = path.join(REPO_ROOT, '.venv', 'bin', 'python');
  if (fs.existsSync(localVenv)) return localVenv;
  return 'python3';
}

export function resolveMapAnythingPython() {
  if (process.env.MAPANYTHING_PYTHON && fs.existsSync(process.env.MAPANYTHING_PYTHON)) {
    return process.env.MAPANYTHING_PYTHON;
  }
  const venvPy = path.join(REPO_ROOT, '.venv-mapanything', 'bin', 'python');
  if (fs.existsSync(venvPy)) return venvPy;
  return resolvePython();
}

export function resolvePgmBin() {
  return (
    process.env.PGM_BIN ||
    path.join(resolveConductorDir(), 'procedural kit', 'procedural-modeling-cpp-9e41e9', 'procgen', 'build-release', 'pgm')
  );
}

export function resolveProcgenRecipes() {
  return (
    process.env.PROCGEN_RECIPES ||
    path.join(resolveConductorDir(), 'procedural kit', 'procedural-modeling-cpp-9e41e9', 'procgen', 'recipes')
  );
}

export function resolveModelBenchDir() {
  return process.env.MODEL_BENCH_DIR || path.join(resolveConductorDir(), 'procedural kit', 'model-bench');
}

export function resolveMujocoAudit() {
  return process.env.MJ_AUDIT || path.join(resolveModelBenchDir(), 'harness', 'mujoco_audit.py');
}

export function resolveStylePython() {
  if (process.env.STYLE_PYTHON && fs.existsSync(process.env.STYLE_PYTHON)) {
    return process.env.STYLE_PYTHON;
  }
  const localVenv = path.join(REPO_ROOT, '.venv', 'bin', 'python');
  if (fs.existsSync(localVenv)) return localVenv;
  return path.join(resolveModelBenchDir(), '.venv-style', 'bin', 'python');
}

export function resolveLoveRocksDir() {
  return process.env.LOVEROCKS_DIR || path.join(resolveConductorDir(), 'love-rocks');
}

export function resolveSam3Ckpt() {
  return process.env.SAM3_CKPT || path.join(resolveConductorDir(), 'sam3.pt');
}
