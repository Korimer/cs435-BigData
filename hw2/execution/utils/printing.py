# pyright: reportMissingTypeArgument=false

import sys
from typing import Any
from pyspark.sql import DataFrame

outputCount = 1 if len(sys.argv) < 3 else int(sys.argv[2])

strOutput: dict[str,Any] = {}
dfOutput: dict[str,str] = {}

def rememberDf(dest: str, df: DataFrame):
    dfOutput[dest] = df_to_string(df,30)

def remember(dest: str, any: Any, ):
    strOutput[dest] = str(any)

def printRemembered():
    print("="*20)
    print("Frames:")
    for k,v in dfOutput.items():
        print("------")
        print(k)
        print("------")
        print(v)
    print("="*20)
    print("{")
    for k,v in strOutput.items():
        print("  " + str(k) + ": " + str(v))
    print("}")

# Claude assisted
def df_to_string(df, n=20, truncate=20) -> str:
    """Return a .show()-like string for a PySpark DataFrame.

    n: max rows to include
    truncate: max chars per cell (0/None/False = no truncation)
    """
    rows = df.limit(n + 1).collect()  # fetch one extra to know if there's more
    has_more = len(rows) > n
    rows = rows[:n]
    cols = df.columns

    def fmt(v):
        s = "null" if v is None else str(v)
        s = s.replace("\n", " ")
        if truncate and len(s) > truncate:
            s = s[: truncate - 3] + "..." if truncate > 3 else s[:truncate]
        return s

    body = [[fmt(v) for v in row] for row in rows]
    widths = [
        max([len(c)] + [len(r[i]) for r in body])
        for i, c in enumerate(cols)
    ]

    sep = "+" + "+".join("-" * w for w in widths) + "+"
    header = "|" + "|".join(c.rjust(w) for c, w in zip(cols, widths)) + "|"
    lines = [sep, header, sep]
    for r in body:
        lines.append("|" + "|".join(v.rjust(w) for v, w in zip(r, widths)) + "|")
    lines.append(sep)
    if has_more:
        lines.append(f"only showing top {n} rows")
    return "\n".join(lines)
