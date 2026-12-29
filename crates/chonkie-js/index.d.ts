export type IncludeDelim = "prev" | "next";
export type TokenizerLike = Tokenizer | string;

export interface Chunk {
  text: string;
  startIndex: number;
  endIndex: number;
  tokenCount: number;
}

export interface CodeChunk extends Chunk {
  context: string[];
  startLine: number;
  endLine: number;
}

export interface RecursiveLevel {
  delimiters: string[];
  include?: IncludeDelim;
}

export interface BlockComment {
  open: string;
  close: string;
  nested?: boolean;
}

export interface LanguageSpec {
  name: string;
  kind?: "brace" | "indent";
  lineComments?: string[];
  blockComment?: BlockComment;
  stringQuotes?: string;
  tripleQuotes?: boolean;
  rawStrings?: boolean;
  attachPrefixes?: string[];
  importPrefixes?: string[];
}

export interface TokenChunkerOptions {
  tokenizer?: TokenizerLike;
  chunkSize?: number;
  chunkOverlap?: number;
}

export interface SentenceChunkerOptions {
  tokenizer?: TokenizerLike;
  chunkSize?: number;
  chunkOverlap?: number;
  delimiters?: string[];
  includeDelim?: IncludeDelim;
}

export interface RecursiveChunkerOptions {
  tokenizer?: TokenizerLike;
  chunkSize?: number;
  levels?: RecursiveLevel[];
}

export interface CodeChunkerOptions {
  tokenizer?: TokenizerLike;
  chunkSize?: number;
  chunkOverlap?: number;
  language?: string;
  spec?: LanguageSpec;
}

export declare class Tokenizer {
  static characters(): Tokenizer;
  static pretrained(repo?: string): Tokenizer;
  static open(path: string): Tokenizer;
  static json(text: string): Tokenizer;
  count(text: string): number;
  countBatch(texts: string[]): number[];
}

export declare class TokenChunker {
  constructor(options?: TokenChunkerOptions);
  chunk(text: string): Chunk[];
  chunkBatch(texts: string[]): Chunk[][];
}

export declare class SentenceChunker {
  constructor(options?: SentenceChunkerOptions);
  chunk(text: string): Chunk[];
  chunkBatch(texts: string[]): Chunk[][];
}

export declare class RecursiveChunker {
  constructor(options?: RecursiveChunkerOptions);
  chunk(text: string): Chunk[];
  chunkBatch(texts: string[]): Chunk[][];
}

export declare class CodeChunker {
  constructor(options?: CodeChunkerOptions);
  chunk(text: string): Chunk[];
  chunkWithContext(text: string): CodeChunk[];
  chunkBatch(texts: string[]): Chunk[][];
}

export interface VisualizerOptions {
  theme?:
    | "pastel"
    | "tiktokenizer"
    | "ocean_breeze"
    | "pastel_dark"
    | "tiktokenizer_dark"
    | "midnight";
  colors?: string[];
  dark?: boolean;
}

export declare class Visualizer {
  constructor(options?: VisualizerOptions);
  renderAnsi(chunks: Chunk[], fullText?: string): string;
  renderHtml(chunks: Chunk[], fullText?: string, title?: string): string;
  print(chunks: Chunk[], fullText?: string): void;
  save(filename: string, chunks: Chunk[], fullText?: string, title?: string): void;
}

export declare function version(): string;
