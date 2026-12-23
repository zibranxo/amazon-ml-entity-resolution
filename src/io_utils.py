"""Reading the raw TSV files and writing submission files."""
import polars as pl

from config import gt_path, source_path


def read_source(split: str, src: int) -> pl.DataFrame:
    """Raw records exactly as provided (no quoting: fields may contain stray quotes)."""
    df = pl.read_csv(source_path(split, src), separator="\t", quote_char=None,
                     infer_schema_length=0, empty_string_is_null=False)
    return df.with_columns(pl.lit(src, dtype=pl.Int8).alias("src"))


def read_all(split: str) -> pl.DataFrame:
    return pl.concat([read_source(split, s) for s in (1, 2, 3)])


def read_gt_pairs() -> pl.DataFrame:
    """Ground truth exploded to one (s1, m) row per true pair."""
    gt = pl.read_csv(gt_path(), separator="\t", quote_char=None, infer_schema_length=0,
                     empty_string_is_null=False)
    return (gt.with_columns(pl.col("matched_entity_ids").str.split(","))
              .explode("matched_entity_ids", empty_as_null=True)
              .filter(pl.col("matched_entity_ids").is_not_null() & (pl.col("matched_entity_ids") != ""))
              .rename({"source1_entity_id": "s1", "matched_entity_ids": "m"}))


def read_gt_ids() -> list:
    gt = pl.read_csv(gt_path(), separator="\t", quote_char=None, infer_schema_length=0,
                     empty_string_is_null=False)
    return gt["source1_entity_id"].to_list()


def write_id_lists(path, header_col: str, s1_ids, mapping: dict) -> None:
    """Write one row per S1 id: ``id<TAB>comma,separated,ids`` (empty when none)."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(f"source1_entity_id\t{header_col}\n")
        for s1 in s1_ids:
            ids = mapping.get(s1)
            f.write(f"{s1}\t{','.join(ids) if ids else ''}\n")
