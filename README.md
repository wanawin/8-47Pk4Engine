# DL_V17_BUCKET_BASIS_FIX

Run with:

```bat
RUN_DL_V17.bat
```

Best Windows extraction path:

```text
C:\DL_V17\
```

This version fixes the Step 2 bucket issue shown in V16.

## Why V16 showed every core = 150

V16 calculated core row-count buckets from the raw Cartesian Step 2 table:

```text
50 stream-gate rows × 3 members = 150 rows per watched core
```

That made every watched core equal, so average/mean/median buckets were meaningless.

## V17 fix

Step 2 now has a sidebar control called **Step 2 bucket-count basis**. This controls which evidence rows are counted to build the above/at/below mean and median bucket labels. It does **not** delete Step 2 rows.

Default bucket basis:

```text
final_x15_positive
```

Other basis choices include major support, good transition, no-bad transition, profile-positive, and a Cartesian reference mode for comparison only.

## Correct path

1. Step 0 loads history/seeds and optional AZ/MD exclusion.
2. Step 1 builds FULL120 enumeration.
3. Step 2 builds broad member rows, corrected transition x15, and separate core/stream mean + median bucket labels.
4. Step 3 lets you manually delete/keep and lock rows.
5. Step 4 ranks remaining locked rows best-to-worst and splits N47 main from N+ borderlines.
6. Step 5 saves outputs.

Final ranking is one unified list, not grouped by stream or core.
