/* Reads the published Parquet files, fetching only the bytes of the columns asked for. */

import { decompress, parquetMetadataAsync, parquetRead } from "../lib/parquet.js";

const compressors = { ZSTD: (input, size) => decompress(input, new Uint8Array(size)) };

/** `file` is {byteLength, slice(start, end)}. Gives one plain array per column; nothing is null-checked. `extra` columns may be missing. */
export async function readColumns(file, wanted, extra = []) {
  const metadata = await parquetMetadataAsync(file);
  const there = new Set(metadata.schema.map(column => column.name));
  const missing = wanted.filter(name => !there.has(name)), names = [...wanted, ...extra.filter(name => there.has(name))];
  if (missing.length) throw new Error(`The published file no longer has: ${missing.join(", ")}.`);
  const out = Object.fromEntries(names.map(name => [name, new Array(Number(metadata.num_rows))]));
  await parquetRead({
    file, metadata, columns: names, compressors,
    onChunk({ columnName, columnData, rowStart }) {
      const column = out[columnName];
      for (let i = 0; i < columnData.length; i++) {
        const value = columnData[i];
        column[rowStart + i] = typeof value === "bigint" ? Number(value) : value ?? null;
      }
    },
  });
  return out;
}

/** Flags come as true/false or as 1/0. */
export const flag = value => value === true || (typeof value === "number" && value !== 0 && !Number.isNaN(value));
export const number = value => value === null || value === undefined ? NaN : Number(value);

/** The layout of a kept file's rows. A copy with another layout is replaced by the shipped or published one. */
export const layoutOf = key => key.startsWith("college-games") ? 4 : 1;
/** Counts the extra details read since. A copy from before them stays in use until the file can be downloaded again. */
export const extrasOf = key => key === "nfl-games" ? 2 : key.startsWith("college-games") ? 1 : 0;
