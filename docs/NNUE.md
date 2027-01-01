# Luminex's network architectures

The specification of every network architecture the engine has read, oldest first, each in the template's
seven parts (the template is last). Today's engine reads the last one. A network is named `luminex_<architecture>_<NN>.nnue`, its architecture
the network name in its section ([ENGINE.md](ENGINE.md#networks) explains the names).

- [V1-GEN768](#v1-gen768): gen768
- [V2-GEN768Q](#v2-gen768q): gen768q
- [V3-GEN768R](#v3-gen768r): gen768r
- [V4-GEN768S](#v4-gen768s): gen768s
- [V5-GEN768T](#v5-gen768t): gen768t
- [V6-GEN768U](#v6-gen768u): gen768u
- [V8-GEN1024W](#v8-gen1024w): gen1024w
- [V9-GEN1024Y](#v9-gen1024y): gen1024y
- [The template](#the-template)

---

## V1-GEN768

### 1. General Metadata
- **Network Name**: gen768
- **Target Engine / Application**: Luminex v6.1.0 to v6.5.1 (shipped as gen768, then retrained as sf1 in v6.2.0 and sfq in v6.3.0 to v6.5.1. The line ended, replaced by gen768r)
- **Primary Use Case**: Chess Position Evaluation
- **Weight Quantization Scheme**: Post-hoc (float training, FT stored float32 in file and int16 x8192 in engine RAM, tail int8 at weight scale 64)
- **Internal Output Scale**: float centipawns (trainer), int32 centipawns (engine tail)

---

### 2. Input Features & Transformer Layer
- **Feature Set Name**: HalfKAv2_hm
- **Input Feature Dimension**: `[24576]` (Sparse boolean vector)
- **Feature Breakdown**:
  1. **Feature Group 1**: King square x piece-square, both colors, horizontal mirror, 32 rows max active
- **Perspective Symmetry**: Dual Perspective (`side-to-move` / `other-side`)

---

### 3. Perspective Accumulator Subnet
- **Input Dimension**: `[24576]` (Sparse boolean)
- **Output Dimension**: `[768]` per perspective
- **Layer Breakdown**:
  - `Sparse Linear`: Input `[24576]` to Output `[768]` | Weights: `FP<f32 file / i16 x8192 RAM>`, Bias: `f32`
  - `Activation`: SCReLU `clamp(in, 0, 1)^2` applied after stm/nstm concatenation

---

### 4. Subnet Selection & Bucketing Logic
- **Routing Factor**: None (single shared tail, and bucketing is a v2 item)
- **Bucket Selection Logic**: n/a
- **Number of Buckets**: `1`
- **Combined Perspective State**: Concatenated `[1536]` tensor (stm `[768]` ++ nstm `[768]`)

---

### 5. Main Subnet Architecture

| Layer Index | Layer Type | Input Shape | Output Shape | Activation / Operation | Fixed-Point Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L2** | Dense Linear | `[1536]` | `[16]` | None | `i8 weights, scale 64` |
| **A2** | Activation | `[16]` | `[16]` | SCReLU `clamp(in,0,1)^2` | requant `min(v>>6, 127)` |
| **L3** | Dense Linear | `[16]` | `[32]` | None | `i8 weights, scale 64` |
| **A3** | Activation | `[32]` | `[32]` | SCReLU `clamp(in,0,1)^2` | requant `min(v>>6, 127)` |
| **Out** | Dense Linear | `[32]` | `[1]` | None | `i8, own scale` |

---

### 6. Output Conversion & Post-Processing
- **Perspective Average Shortcut**: None
- **Output Addition**: None
- **Final Rescaling Formula**:
  $$
  \text{Value} = \text{float}(out) \times 300 = \text{centipawns (stm-relative)}
  $$
- **Final Return Type**: Float / Centipawns (stm-relative, which negamax consumes directly)

---

### 7. Dataflow Execution Diagram (Text Pipeline)

```text
[ Board State ]
│
├──► Side-To-Move Perspective ──► Sparse Linear [24576->768] ──────┐
│                                                                  ├─► concat [1536]
└──► Opponent Perspective    ──► Sparse Linear [24576->768] ──────┘        │
                                                                           ▼
                                                            SCReLU clamp(0,1)^2
                                                                           │
                                                                           ▼
                                                            Dense Linear [1536->16]
                                                                           │
                                                            SCReLU clamp(0,1)^2
                                                                           │
                                                                           ▼
                                                            Dense Linear [16->32]
                                                                           │
                                                            SCReLU clamp(0,1)^2
                                                                           │
                                                                           ▼
                                                            Dense Linear [32->1]
                                                                           │
                                                                     x 300 (cp)
                                                                           │
                                                                           ▼
                                                            [ Evaluation Output ]
```

---

## V2-GEN768Q

### 1. General Metadata
- **Network Name**: gen768q
- **Target Engine / Application**: None: a design that was never trained or released
- **Primary Use Case**: Chess Position Evaluation
- **Weight Quantization Scheme**: Post-hoc (float training, FT stored float32 in file and int16 x8192 in engine RAM, tail int8 at weight scale 64)
- **Internal Output Scale**: float centipawns (trainer), int32 centipawns (engine tail)

---

### 2. Input Features & Transformer Layer
- **Feature Set Name**: HalfKAv2_hm + Pawn Conjunctions
- **Input Feature Dimension**: `[24704]` with groups 1 and 2, `[25185]` with all five
- **Feature Breakdown**:
  1. **Feature Group 1**: King square x piece-square, both colors, horizontal mirror, 24576 indices (gen768 set unchanged)
  2. **Feature Group 2**: Passed pawn, `24576 + side*64 + (pov==BLACK ? sq^56 : sq)`, side in {own, other} relative to the side to move. **128 indices, pooled across perspectives (no perspective multiplier: which half of the concat fires carries it), king-independent, vertical flip only, NO horizontal mirror** (rook-file vs centre-file is absolute signal).
  3. **Feature Group 3**: Isolated pawn, same indexing as Group 2, 128 indices. Optional.
  4. **Feature Group 4**: Doubled pawn, same indexing, 128 indices. Optional.
  5. **Feature Group 5**: King shelter, conjunction-only, 225 indices. Optional.
- **Perspective Symmetry**: Dual Perspective (`side-to-move` / `other-side`)

---

### 3. Perspective Accumulator Subnet
- **Input Dimension**: per Feature Group table (Sparse boolean)
- **Output Dimension**: `[768]` per perspective
- **Layer Breakdown**:
  - `Sparse Linear`: Input `[N]` to Output `[768]` | Weights: `FP<f32 file / i16 x8192 RAM>`, Bias: `f32`
  - `Activation`: SCReLU `clamp(in, 0, 1)^2` applied after stm/nstm concatenation

---

### 4. Subnet Selection & Bucketing Logic
- **Routing Factor**: Total piece count (men on board, kings included)
- **Bucket Selection Logic**: `Index = min(7, (32 - piece_count) / 4)`
- **Number of Buckets**: `8`
- **Combined Perspective State**: Concatenated `[1536]` tensor (stm `[768]` ++ nstm `[768]`) fed into the selected Main Subnet

---

### 5. Main Subnet Architecture

| Layer Index | Layer Type | Input Shape | Output Shape | Activation / Operation | Fixed-Point Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L2** | Dense Linear | `[1536]` | `[16]` | None | `i8 weights, scale 64` |
| **A2** | Activation | `[16]` | `[16]` | SCReLU `clamp(in,0,1)^2` | requant `min(v>>6, 127)` |
| **L3** | Dense Linear | `[16]` | `[32]` | None | `i8 weights, scale 64` |
| **A3** | Activation | `[32]` | `[32]` | SCReLU `clamp(in,0,1)^2` | requant `min(v>>6, 127)` |
| **Out** | Dense Linear | `[32]` | `[1]` | None | `i8, own scale` |

---

### 6. Output Conversion & Post-Processing
- **Perspective Average Shortcut**: None
- **Output Addition**: None
- **Final Rescaling Formula**:
  $$
  \text{Value} = \text{float}(out) \times 300 = \text{centipawns (stm-relative)}
  $$
- **Final Return Type**: Float / Centipawns (stm-relative, which negamax consumes directly)

---

### 7. Dataflow Execution Diagram (Text Pipeline)

```text
[ Board State ]
│
├──► Side-To-Move Perspective ──► Sparse Linear [N->768] ──┐
│                                                           ├─► concat [1536]
└──► Opponent Perspective    ──► Sparse Linear [N->768] ──┘        │
                                                                    ▼
                                                     SCReLU clamp(0,1)^2
                                                                    │
                                                            (bucket routing)
                                                                    │
                                                                    ▼
                                                    Dense Linear [1536->16]
                                                    SCReLU -> [16->32] -> SCReLU
                                                    Dense Linear [32->1] -> x 300 (cp)
                                                                    │
                                                                    ▼
                                                        [ Evaluation Output ]
```

---

## V3-GEN768R

### 1. General Metadata
- **Network Name**: gen768r
- **Target Engine / Application**: Luminex v6.6.0, its only release (LNB8 net format, and the line ended with gen768r_06q)
- **Primary Use Case**: Chess Position Evaluation
- **Weight Quantization Scheme**: Post-hoc (float training, FT stored float32 in the file and int16 x8192 in engine RAM, dense layers int8 with one scale per layer per bucket)
- **Internal Output Scale**: float centipawns (trainer), int32 centipawns (engine)

---

### 2. Input Features & Transformer Layer
- **Feature Set Name**: HalfKAv2_hm
- **Input Feature Dimension**: `[24576]` per perspective (Sparse boolean vector)
- **Feature Breakdown**:
  1. **Feature Group 1**: King bucket (32, horizontally mirrored) x piece-square (12 piece types x 64 squares = 768), kings included. At most 32 active rows
- **Perspective Symmetry**: Dual Perspective (`side-to-move` / `other-side`)

---

### 3. Perspective Accumulator Subnet
- **Input Dimension**: `[24576]` (Sparse boolean)
- **Output Dimension**: `[1536]` (Combined `[768]` side-to-move + `[768]` other side)
- **Layer Breakdown**:
  - `Sparse Linear`: Input `[24576]` to Output `[768]` per perspective | Weights: `FP<f32 file / i16, x8192 RAM>`, Bias: `FP<f32 file / i32, x8192 RAM>`
  - `Activation`: SCReLU `clamp(in, 0, 1)^2` after the stm / nstm concatenation, requantized to `u8` (x127)

---

### 4. Subnet Selection & Bucketing Logic
- **Routing Factor**: Piece count (men on the board, kings included)
- **Bucket Selection Logic**: `Index = (piece_count - 1) * 8 / 32` (2-4, 5-8, ..., 29-32 men)
- **Number of Buckets**: `8` (Main Subnets `0` through `7`)
- **Combined Perspective State**: Concatenated `[1536]` tensor fed into the selected Main Subnet

---

### 5. Main Subnet Architecture

| Layer Index | Layer Type | Input Shape | Output Shape | Activation / Operation | Fixed-Point Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L2** | Dense Linear | `[1536]` | `[16]` | SCReLU `clamp(in, 0, 1)^2`, requantized to `u8` (x127) | `i8` weights (per-bucket scale), `f32` bias |
| **L3** | Dense Linear | `[16]` | `[32]` | SCReLU `clamp(in, 0, 1)^2`, requantized to `u8` (x127) | `i8` weights (per-bucket scale), `f32` bias |
| **Out** | Dense Linear | `[32]` | `[1]` | None | `i8` weights (own scale), `f32` bias |

---

### 6. Output Conversion & Post-Processing
- **Perspective Average Shortcut**: None
- **Output Addition**: None
- **Final Rescaling Formula**:
  $$
  \text{Value} = \text{round}(out \times 300)
  $$
- **Final Return Type**: Signed Integer (`int32`) / Centipawns, side-to-move relative

---

### 7. Dataflow Execution Diagram (Text Pipeline)

```text
[ Board State ]
│
├──► Side-To-Move Perspective ──► Sparse Linear [24576 -> 768] ──┐
│                                                                 ├─► Accumulator [1536]
└──► Opponent Perspective    ──► Sparse Linear [24576 -> 768] ──┘         │
                                                                          ▼
                                                               SCReLU clamp(0,1)^2 -> u8
                                                                          │
                                                              Bucket Routing Logic
                                                           (piece_count - 1) * 8 / 32
                                                                          │
                          ┌───────────────────────────────────────────────┴───────────────────────────────────────────────┐
                          ▼                                                                                               ▼
                    [ Main Subnet 0 ]                                                                                 [ Main Subnet 7 ]
                          │                                                                                               │
                  Dense Linear (16)                                                                               Dense Linear (16)
                          │                                                                                               │
                  SCReLU clamp(0,1)^2                                                                             SCReLU clamp(0,1)^2
                          │                                                                                               │
                  Dense Linear (32)                                                                               Dense Linear (32)
                          │                                                                                               │
                  SCReLU clamp(0,1)^2                                                                             SCReLU clamp(0,1)^2
                          │                                                                                               │
                  Dense Linear (1)                                                                                Dense Linear (1)
                          └───────────────────────────────────────────────┬───────────────────────────────────────────────┘
                                                                          │
                                                                          ▼
                                                                  x 300 -> int32
                                                                          │
                                                                          ▼
                                                             [ Evaluation Output ]
```

---

## V4-GEN768S

### 1. General Metadata
- **Network Name**: gen768s
- **Target Engine / Application**: None: main's network between v6.6.0 and v6.7.0 (gen768s_01q, then gen768s_03q), in no release, replaced by gen768t (LNS1 net format: gen768r's LNB8 plus one error head per output bucket)
- **Primary Use Case**: Chess position evaluation, and the evaluation's own expected error, read by the search's pruning margins
- **Weight Quantization Scheme**: QAT, as gen768r_03q and 04q (feature layer on the engine's int16 grid x8192, dense layers int8 with one scale per layer per bucket). The error head trains after the value net, on its frozen accumulator, through the same int8 rounding
- **Internal Output Scale**: float centipawns (trainer), int32 centipawns (engine), for both outputs

---

### 2. Input Features & Transformer Layer
- **Feature Set Name**: HalfKAv2_hm (unchanged from gen768r)
- **Input Feature Dimension**: `[24576]` per perspective (Sparse boolean vector)
- **Feature Breakdown**:
  1. **Feature Group 1**: King bucket (32, horizontally mirrored) x piece-square (12 piece types x 64 squares = 768), kings included. At most 32 active rows
- **Perspective Symmetry**: Dual Perspective (`side-to-move` / `other-side`)

---

### 3. Perspective Accumulator Subnet
- **Input Dimension**: `[24576]` (Sparse boolean)
- **Output Dimension**: `[1536]` (Combined `[768]` side-to-move + `[768]` other side), shared by the value tail and the error head
- **Layer Breakdown**:
  - `Sparse Linear`: Input `[24576]` to Output `[768]` per perspective | Weights: `FP<i16, x8192>`, Bias: `FP<i32, x8192>`
  - `Activation`: SCReLU `clamp(in, 0, 1)^2` after the stm / nstm concatenation, requantized to `u8` (x127)

---

### 4. Subnet Selection & Bucketing Logic
- **Routing Factor**: Piece count (men on the board, kings included)
- **Bucket Selection Logic**: `Index = (piece_count - 1) * 8 / 32` (2-4, 5-8, ..., 29-32 men)
- **Number of Buckets**: `8`. Each bucket holds a value tail and an error head
- **Combined Perspective State**: Concatenated `[1536]` tensor fed into the selected bucket's value tail, and into its error head when the search asks for it

---

### 5. Main Subnet Architecture

Value tail (per bucket, every evaluation, and unchanged from gen768r: the capacity test keeps L2 at 16, Luminex-NNUE's DEVLOG §19 S2):

| Layer Index | Layer Type | Input Shape | Output Shape | Activation / Operation | Fixed-Point Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L2** | Dense Linear | `[1536]` | `[16]` | SCReLU `clamp(in, 0, 1)^2`, requantized to `u8` (x127) | `i8` weights (per-bucket scale), `f32` bias |
| **L3** | Dense Linear | `[16]` | `[32]` | SCReLU `clamp(in, 0, 1)^2`, requantized to `u8` (x127) | `i8` weights (per-bucket scale), `f32` bias |
| **Out** | Dense Linear | `[32]` | `[1]` | None | `i8` weights (own scale), `f32` bias |

Error head (per bucket, computed only where the search reads it):

| Layer Index | Layer Type | Input Shape | Output Shape | Activation / Operation | Fixed-Point Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **E1** | Dense Linear | `[1536]` | `[8]` | SCReLU `clamp(in, 0, 1)^2`, requantized to `u8` (x127) | `i8` weights (per-bucket scale), `f32` bias |
| **E2** | Dense Linear | `[8]` | `[1]` | ReLU `max(0, in)` | `i8` weights (own scale), `f32` bias |

---

### 6. Output Conversion & Post-Processing
- **Perspective Average Shortcut**: None
- **Output Addition**: None
- **Final Rescaling Formula**:
  $$
  \text{Value} = \text{round}(out \times 300) \qquad \text{Error} = \text{round}(e \times 300)
  $$
  Error is non-negative: the predicted size of the gap between this static evaluation and a deep search's value of the position (the label and the quantile are set by Luminex-NNUE's DEVLOG §19, gate 1)
- **Final Return Type**: Signed Integer (`int32`) / Centipawns, side-to-move relative (value), and unsigned centipawns (error)

---

### 7. Dataflow Execution Diagram (Text Pipeline)

```text
[ Board State ]
│
├──► Side-To-Move Perspective ──► Sparse Linear [24576 -> 768] ──┐
│                                                                 ├─► Accumulator [1536]
└──► Opponent Perspective    ──► Sparse Linear [24576 -> 768] ──┘         │
                                                                          ▼
                                                               SCReLU clamp(0,1)^2 -> u8
                                                                          │
                                                              Bucket Routing Logic
                                                           (piece_count - 1) * 8 / 32
                                                                          │
                          ┌───────────────────────────────────────────────┴───────────────────────────┐
                          ▼                                                                           ▼
             [ Value tail, bucket b ]                                                  [ Error head, bucket b ]
                          │                                                          (only when the search asks)
                  Dense Linear (16)                                                                   │
                          │                                                                   Dense Linear (8)
                  SCReLU clamp(0,1)^2                                                                 │
                          │                                                                   SCReLU clamp(0,1)^2
                  Dense Linear (32)                                                                   │
                          │                                                                   Dense Linear (1)
                  SCReLU clamp(0,1)^2                                                                 │
                          │                                                                     ReLU max(0, x)
                  Dense Linear (1)                                                                    │
                          │                                                                    x 300 -> cp
                    x 300 -> int32                                                                    │
                          │                                                                           ▼
                          ▼                                                          [ Expected error (cp) ]
               [ Evaluation Output ]                                               read by the pruning margins
```

---

## V5-GEN768T

### 1. General Metadata
- **Network Name**: gen768t
- **Target Engine / Application**: None: main's network between v6.6.0 and v6.7.0 (gen768t_01q to gen768t_05q), in no release, replaced by gen768u (LNT8 net format: LNR8 plus a relation table)
- **Primary Use Case**: Chess Position Evaluation
- **Weight Quantization Scheme**: QAT (piece-square table int16 on the engine's x2048 grid, relation table int8 in steps of 1/128, dense layers int8 with one scale per row and `f32` biases)
- **Internal Output Scale**: float centipawns (trainer), int32 centipawns (engine)

---

### 2. Input Features & Transformer Layer
- **Feature Set Name**: HalfKAv2_hm + attack relations + pawn pairs (threat inputs: prior art in Stockfish's Full_Threats and PP_3Wide (from Pawnocchio) and in other engines, listed in docs/ENGINE.md)
- **Input Feature Dimension**: `[24576]` + `[55960]` per perspective (Sparse boolean vector)
- **Feature Breakdown**:
  1. **Feature Group 1**: King bucket (32, horizontally mirrored) x piece-square (12 piece types x 64 squares = 768), kings included. At most 32 active rows
  2. **Feature Group 2**: Attack relations (54,472): a piece attacking a piece of either colour (a pawn on its two capture squares, a knight or king on its jumps, a bishop, rook or queen along each line up to the first occupied square), on squares oriented as group 1, without the king bucket. Not features: a king as the victim, the perspective's own king as the attacker, a pawn attacking a pawn (group 3). A mutual attack between two pieces is one feature
  3. **Feature Group 3**: Pawn pairs (1,488): two pawns of either colour on the same or adjacent files, oriented as group 1. A pair is active only when one pawn attacks the other's square (210 rows). Groups 2 and 3 together have at most 248 active rows
- **Perspective Symmetry**: Dual Perspective (`side-to-move` / `other-side`)

---

### 3. Perspective Accumulator Subnet
- **Input Dimension**: `[24576]` + `[55960]` (Sparse boolean)
- **Output Dimension**: `[1536]` (Combined `[768]` side-to-move + `[768]` other side)
- **Layer Breakdown**:
  - `Sparse Linear (piece-squares)`: Input `[24576]` to Output `[768]` per perspective | Weights: `FP<i16, x2048>`, Bias: `FP<i32, x2048>`
  - `Sparse Linear (relations)`: Input `[55960]` to Output `[256]` per perspective | Weights: `FP<i8, x128>`, no bias
  - `Combination`: lanes `0..255`: `sat16(psq + clamp(rel, -511, 511) * 16)` on the x2048 grid, and lanes `256..767`: `psq`
  - `Activation`: SCReLU `clamp(in, 0, 1)^2` after the stm / nstm concatenation, requantized to `u8` (x127)

---

### 4. Subnet Selection & Bucketing Logic
- **Routing Factor**: Piece count (men on the board, kings included)
- **Bucket Selection Logic**: `Index = (piece_count - 1) * 8 / 32` (2-4, 5-8, ..., 29-32 men)
- **Number of Buckets**: `8`. Each bucket holds a value tail and the two heads
- **Combined Perspective State**: Concatenated `[1536]` tensor fed into the selected bucket's value tail

---

### 5. Main Subnet Architecture

Value tail (per bucket, every evaluation):

| Layer Index | Layer Type | Input Shape | Output Shape | Activation / Operation | Fixed-Point Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L2** | Dense Linear | `[1536]` | `[16]` | SCReLU `clamp(in, 0, 1)^2`, requantized to `u8` (x127) | `i8` weights (one scale per row), `f32` bias |
| **L3** | Dense Linear | `[16]` | `[32]` | SCReLU `clamp(in, 0, 1)^2`, requantized to `u8` (x127) | `i8` weights (one scale per row), `f32` bias |
| **Out** | Dense Linear | `[32]` | `[1]` | None | `i8` weights (own scale), `f32` bias |

Heads (per bucket, stored after the tails but not computed by the engine):

| Layer Index | Layer Type | Input Shape | Output Shape | Activation / Operation | Fixed-Point Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Error** | Linear Readout | `[1536]` + `\|v\| / 400` | `[1]` | clamp to `[0, 1]` | `i8` weights (one scale per head), `f32` coefficient and bias |
| **Draw** | Linear Readout | `[1536]` + `\|v\| / 400` | `[1]` | clamp to `[0, 1]` | `i8` weights (one scale per head), `f32` coefficient and bias |

---

### 6. Output Conversion & Post-Processing
- **Perspective Average Shortcut**: None
- **Output Addition**: None
- **Final Rescaling Formula**:
  $$
  \text{Value} = \text{round}(out \times 300)
  $$
- **Final Return Type**: Signed Integer (`int32`) / Centipawns, side-to-move relative

---

### 7. Dataflow Execution Diagram (Text Pipeline)

```text
[ Board State ]
│
├──► Side-To-Move Perspective ──┬──► Piece-squares: Sparse Linear [24576 -> 768] ──────────────────┐
│                               └──► Relations: Sparse Linear [55960 -> 256]                       │
│                                    clamp(-511, 511) x 16 -> + lanes 0..255 (saturating) ─────────┤
│                                                                                                  ├─► Accumulator [1536]
└──► Opponent Perspective ──────┬──► Piece-squares: Sparse Linear [24576 -> 768] ──────────────────┤         │
                                └──► Relations: Sparse Linear [55960 -> 256]                       │         │
                                     clamp(-511, 511) x 16 -> + lanes 0..255 (saturating) ─────────┘         │
                                                                                                             ▼
                                                                                              SCReLU clamp(0,1)^2 -> u8
                                                                                                             │
                                                                                                 Bucket Routing Logic
                                                                                              (piece_count - 1) * 8 / 32
                                                                                                             │
                                                                                                             ▼
                                                                                               [ Value tail, bucket b ]
                                                                                                             │
                                                                                                     Dense Linear (16)
                                                                                                             │
                                                                                                     SCReLU clamp(0,1)^2
                                                                                                             │
                                                                                                     Dense Linear (32)
                                                                                                             │
                                                                                                     SCReLU clamp(0,1)^2
                                                                                                             │
                                                                                                     Dense Linear (1)
                                                                                                             │
                                                                                                       x 300 -> int32
                                                                                                             │
                                                                                                             ▼
                                                                                                 [ Evaluation Output ]
```

---

## V6-GEN768U

### 1. General Metadata
- **Network Name**: gen768u
- **Target Engine / Application**: Luminex v6.7.0 (LNT8 net format with 73,728 piece-square rows: the table once per phase block)
- **Primary Use Case**: Chess Position Evaluation
- **Weight Quantization Scheme**: QAT (piece-square tables int16 on the engine's x2048 grid, relation table int8 in steps of 1/128, dense layers int8 with one scale per row and `f32` biases)
- **Internal Output Scale**: float centipawns (trainer), int32 centipawns (engine)

---

### 2. Input Features & Transformer Layer
- **Feature Set Name**: HalfKAv2_hm by phase block + attack relations + pawn pairs (phase blocks: Triumviratus's input buckets by piece count, related to Stockfish's K32H3. Threat inputs: prior art in Stockfish's Full_Threats and PP_3Wide (from Pawnocchio) and in other engines. docs/ENGINE.md lists those and where both ideas are older)
- **Input Feature Dimension**: `[73728]` + `[55960]` per perspective (Sparse boolean vector)
- **Feature Breakdown**:
  1. **Feature Group 1**: Phase block (3, by the men on the board, kings and pawns included: block 0 for 26 or more, 1 for 13 to 25, 2 for 12 or fewer) x king bucket (32, horizontally mirrored) x piece-square (12 piece types x 64 squares = 768), kings included: feature = block x 24,576 + the HalfKAv2_hm index, the same block for both perspectives. At most 32 active rows
  2. **Feature Group 2**: Attack relations (54,472): a piece attacking a piece of either colour (a pawn on its two capture squares, a knight or king on its jumps, a bishop, rook or queen along each line up to the first occupied square), on squares oriented as group 1, without the king bucket or the block. Not features: a king as the victim, the perspective's own king as the attacker, a pawn attacking a pawn (group 3). A mutual attack between two pieces is one feature
  3. **Feature Group 3**: Pawn pairs (1,488): two pawns of either colour on the same or adjacent files, oriented as group 1. A pair is active only when one pawn attacks the other's square (210 rows). Groups 2 and 3 together have at most 248 active rows
- **Perspective Symmetry**: Dual Perspective (`side-to-move` / `other-side`)

---

### 3. Perspective Accumulator Subnet
- **Input Dimension**: `[73728]` + `[55960]` (Sparse boolean)
- **Output Dimension**: `[1536]` (Combined `[768]` side-to-move + `[768]` other side)
- **Layer Breakdown**:
  - `Sparse Linear (piece-squares)`: Input `[73728]` (three blocks of `[24576]`) to Output `[768]` per perspective | Weights: `FP<i16, x2048>`, Bias: `FP<i32, x2048>` (one bias for every block)
  - `Sparse Linear (relations)`: Input `[55960]` to Output `[256]` per perspective | Weights: `FP<i8, x128>`, no bias
  - `Combination`: lanes `0..255`: `sat16(psq + clamp(rel, -511, 511) * 16)` on the x2048 grid, and lanes `256..767`: `psq`
  - `Activation`: SCReLU `clamp(in, 0, 1)^2` after the stm / nstm concatenation, requantized to `u8` (x127)

---

### 4. Subnet Selection & Bucketing Logic
- **Routing Factor**: Piece count (men on the board, kings included), twice: the feature layer's phase block and the output bucket
- **Bucket Selection Logic**: phase block `0` for 26 or more men, `1` for 13 to 25, `2` for 12 or fewer. Output bucket `Index = (piece_count - 1) * 8 / 32` (2-4, 5-8, ..., 29-32 men)
- **Number of Buckets**: `3` phase blocks of the piece-square table and `8` output buckets, each holding a value tail
- **Combined Perspective State**: Concatenated `[1536]` tensor fed into the selected bucket's value tail

---

### 5. Main Subnet Architecture

Value tail (per bucket, every evaluation):

| Layer Index | Layer Type | Input Shape | Output Shape | Activation / Operation | Fixed-Point Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L2** | Dense Linear | `[1536]` | `[16]` | SCReLU `clamp(in, 0, 1)^2`, requantized to `u8` (x127) | `i8` weights (one scale per row), `f32` bias |
| **L3** | Dense Linear | `[16]` | `[32]` | SCReLU `clamp(in, 0, 1)^2`, requantized to `u8` (x127) | `i8` weights (one scale per row), `f32` bias |
| **Out** | Dense Linear | `[32]` | `[1]` | None | `i8` weights (own scale), `f32` bias |

---

### 6. Output Conversion & Post-Processing
- **Perspective Average Shortcut**: None
- **Output Addition**: None
- **Final Rescaling Formula**:
  $$
  \text{Value} = \text{round}(out \times 300)
  $$
- **Final Return Type**: Signed Integer (`int32`) / Centipawns, side-to-move relative

---

### 7. Dataflow Execution Diagram (Text Pipeline)

```text
[ Board State ] ──► phase block p by the men on the board: 0 for 26 or more, 1 for 13 to 25, 2 for 12 or fewer
│
├──► Side-To-Move Perspective ──┬──► Piece-squares: Sparse Linear [73728 -> 768], block p ─────────┐
│                               └──► Relations: Sparse Linear [55960 -> 256]                       │
│                                    clamp(-511, 511) x 16 -> + lanes 0..255 (saturating) ─────────┤
│                                                                                                  ├─► Accumulator [1536]
└──► Opponent Perspective ──────┬──► Piece-squares: Sparse Linear [73728 -> 768], block p ─────────┤         │
                                └──► Relations: Sparse Linear [55960 -> 256]                       │         │
                                     clamp(-511, 511) x 16 -> + lanes 0..255 (saturating) ─────────┘         │
                                                                                                             ▼
                                                                                              SCReLU clamp(0,1)^2 -> u8
                                                                                                             │
                                                                                                 Bucket Routing Logic
                                                                                              (piece_count - 1) * 8 / 32
                                                                                                             │
                                                                                                             ▼
                                                                                               [ Value tail, bucket b ]
                                                                                                             │
                                                                                                     Dense Linear (16)
                                                                                                             │
                                                                                                     SCReLU clamp(0,1)^2
                                                                                                             │
                                                                                                     Dense Linear (32)
                                                                                                             │
                                                                                                     SCReLU clamp(0,1)^2
                                                                                                             │
                                                                                                     Dense Linear (1)
                                                                                                             │
                                                                                                       x 300 -> int32
                                                                                                             │
                                                                                                             ▼
                                                                                                 [ Evaluation Output ]
```

---

## V8-GEN1024W

### 1. General Metadata
- **Network Name**: gen1024w
- **Target Engine / Application**: Luminex between v6.7.0 and v6.8.0 (LNT8 net format, layout 2: after the relation rows the table holds further families of rows, each named and with the keys of its vocabulary. No network of the design V7 was used by the engine)
- **Primary Use Case**: Chess Position Evaluation
- **Weight Quantization Scheme**: QAT (piece-square tables int16 on the engine's x2048 grid, relation table int8 in steps of 1/128, dense layers int8 with one scale per row and `f32` biases)
- **Internal Output Scale**: float centipawns (trainer), int32 centipawns (engine)

---

### 2. Input Features & Transformer Layer
- **Feature Set Name**: HalfKAv2_hm by phase block + attack relations + pawn pairs + pawn shapes + balance + passed pawns (groups 1 to 3 as in V6, with the same prior art. One row for a whole local pattern is Michael Buro's idea, from his Othello program Logistello)
- **Input Feature Dimension**: `[73728]` + `[121724]` per perspective (Sparse boolean vector)
- **Feature Breakdown**:
  1. **Feature Group 1**: Phase block (3, by the men on the board, kings and pawns included: block 0 for 26 or more, 1 for 13 to 25, 2 for 12 or fewer) x king bucket (32, horizontally mirrored) x piece-square (12 piece types x 64 squares = 768), kings included: feature = block x 24,576 + the HalfKAv2_hm index, the same block for both perspectives. At most 32 active rows
  2. **Feature Group 2**: Attack relations (54,472): a piece attacking a piece of either colour (a pawn on its two capture squares, a knight or king on its jumps, a bishop, rook or queen along each line up to the first occupied square), on squares oriented as group 1, without the king bucket or the block. Not features: a king as the victim, the perspective's own king as the attacker, a pawn attacking a pawn (group 3). A mutual attack between two pieces is one feature
  3. **Feature Group 3**: Pawn pairs (1,488): two pawns of either colour on the same or adjacent files, oriented as group 1. A pair is active only when one pawn attacks the other's square (210 rows). Groups 2 and 3 together have at most 248 active rows
  4. **Feature Group 4**: Pawn shapes (39,117): for each of the six windows of three neighbouring files (a to c up to f to h, oriented as group 1), the exact squares of both sides' pawns on ranks 2 to 7. 37,821 rows are the shapes of the network's vocabulary. Any other shape has a coarse row (1,296): the window (6) x what stands on each of its three files (6: no pawn, own pawns, enemy pawns, and with both a pair locked head on, some still to meet, or all past each other). Always 6 active rows
  5. **Feature Group 5**: Balance (16,279): each side's knights, bishops and rooks (up to 2 of each) and queens (none or some), whether two single bishops run on opposite colours, each side's pawns on either half of the board (up to 4) and its passed pawns (up to 2), where the vocabulary has it. Else the same pieces with each side's number of pawns and whether one half of the board has none, else one last row. Always 1 active row
  6. **Feature Group 6**: Passed pawns (10,368), one row for each on its fifth rank or further: whose it is (2) x its rank (3) x its file's distance from the edge (4) x its next square (4: free, free but attacked by the enemy, held by an own piece, held by an enemy piece) x whether the enemy attacks the queening square (2) x the enemy king's distance to that square (6) x the own king's to the next square (3) x the enemy's force (3: pawns alone, minor pieces, a rook or queen). At most 16 active rows
- **Perspective Symmetry**: Dual Perspective (`side-to-move` / `other-side`)

---

### 3. Perspective Accumulator Subnet
- **Input Dimension**: `[73728]` + `[121724]` (Sparse boolean)
- **Output Dimension**: `[2048]` (Combined `[1024]` side-to-move + `[1024]` other side)
- **Layer Breakdown**:
  - `Sparse Linear (piece-squares)`: Input `[73728]` (three blocks of `[24576]`) to Output `[1024]` per perspective | Weights: `FP<i16, x2048>`, Bias: `FP<i32, x2048>` (one bias for every block)
  - `Sparse Linear (relations and groups 4 to 6)`: Input `[121724]` to Output `[256]` per perspective | Weights: `FP<i8, x128>`, no bias
  - `Combination`: lanes `0..255`: `sat16(psq + clamp(rel, -511, 511) * 16)` on the x2048 grid, and lanes `256..1023`: `psq`
  - `Activation`: SCReLU `clamp(in, 0, 1)^2` after the stm / nstm concatenation, requantized to `u8` (x127)

---

### 4. Subnet Selection & Bucketing Logic
- **Routing Factor**: Piece count (men on the board, kings included), twice: the feature layer's phase block and the output bucket
- **Bucket Selection Logic**: phase block `0` for 26 or more men, `1` for 13 to 25, `2` for 12 or fewer. Output bucket `Index = (piece_count - 1) * 8 / 32` (2-4, 5-8, ..., 29-32 men)
- **Number of Buckets**: `3` phase blocks of the piece-square table and `8` output buckets, each holding a value tail
- **Combined Perspective State**: Concatenated `[2048]` tensor fed into the selected bucket's value tail

---

### 5. Main Subnet Architecture

Value tail (per bucket, every evaluation):

| Layer Index | Layer Type | Input Shape | Output Shape | Activation / Operation | Fixed-Point Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L2** | Dense Linear | `[2048]` | `[8]` | SCReLU `clamp(in, 0, 1)^2`, requantized to `u8` (x127) | `i8` weights (one scale per row), `f32` bias |
| **L3** | Dense Linear | `[8]` | `[32]` | SCReLU `clamp(in, 0, 1)^2`, requantized to `u8` (x127) | `i8` weights (one scale per row), `f32` bias |
| **Out** | Dense Linear | `[32]` | `[1]` | None | `i8` weights (own scale), `f32` bias |

---

### 6. Output Conversion & Post-Processing
- **Perspective Average Shortcut**: None
- **Output Addition**: None
- **Final Rescaling Formula**:
  $$
  \text{Value} = \text{round}(out \times 300)
  $$
- **Final Return Type**: Signed Integer (`int32`) / Centipawns, side-to-move relative

---

### 7. Dataflow Execution Diagram (Text Pipeline)

```text
[ Board State ] ──► phase block p by the men on the board: 0 for 26 or more, 1 for 13 to 25, 2 for 12 or fewer
│
├──► Side-To-Move Perspective ──┬──► Piece-squares: Sparse Linear [73728 -> 1024], block p ────────┐
│                               └──► Relations, shapes, balance, passed pawns: [121724 -> 256]     │
│                                    clamp(-511, 511) x 16 -> + lanes 0..255 (saturating) ─────────┤
│                                                                                                  ├─► Accumulator [2048]
└──► Opponent Perspective ──────┬──► Piece-squares: Sparse Linear [73728 -> 1024], block p ────────┤         │
                                └──► Relations, shapes, balance, passed pawns: [121724 -> 256]     │         │
                                     clamp(-511, 511) x 16 -> + lanes 0..255 (saturating) ─────────┘         │
                                                                                                             ▼
                                                                                              SCReLU clamp(0,1)^2 -> u8
                                                                                                             │
                                                                                                 Bucket Routing Logic
                                                                                              (piece_count - 1) * 8 / 32
                                                                                                             │
                                                                                                             ▼
                                                                                               [ Value tail, bucket b ]
                                                                                                             │
                                                                                                      Dense Linear (8)
                                                                                                             │
                                                                                                     SCReLU clamp(0,1)^2
                                                                                                             │
                                                                                                     Dense Linear (32)
                                                                                                             │
                                                                                                     SCReLU clamp(0,1)^2
                                                                                                             │
                                                                                                     Dense Linear (1)
                                                                                                             │
                                                                                                       x 300 -> int32
                                                                                                             │
                                                                                                             ▼
                                                                                                 [ Evaluation Output ]
```

---

## V9-GEN1024Y

### 1. General Metadata
- **Network Name**: gen1024y
- **Target Engine / Application**: Luminex v6.8.0 (LNY8 net format: LNT8's layout 2 with both tables of the first layer in bytes and a family of rows for touching pawns. The header names a lane's steps to 1.0 and the first step above each of the two windows)
- **Primary Use Case**: Chess Position Evaluation
- **Weight Quantization Scheme**: QAT (piece-square tables and relation table int8 in steps of 1/90, dense layers int8 with one scale per row and `f32` biases)
- **Internal Output Scale**: float centipawns (trainer), int32 centipawns (engine)

---

### 2. Input Features & Transformer Layer
- **Feature Set Name**: HalfKAv2_hm by phase block + attack relations + touching pawns + pawn shapes + balance + passed pawns (groups 1 and 2 as in V6, with the same prior art. One row for a whole local pattern is Michael Buro's idea, from his Othello program Logistello)
- **Input Feature Dimension**: `[73728]` + `[123299]` per perspective (Sparse boolean vector)
- **Feature Breakdown**:
  1. **Feature Group 1**: Phase block (3, by the men on the board, kings and pawns included: block 0 for 26 or more, 1 for 13 to 25, 2 for 12 or fewer) x king bucket (32, horizontally mirrored) x piece-square (12 piece types x 64 squares = 768), kings included: feature = block x 24,576 + the HalfKAv2_hm index, the same block for both perspectives. At most 32 active rows
  2. **Feature Group 2**: Attack relations (54,472): a piece attacking a piece of either colour (a pawn on its two capture squares, a knight or king on its jumps, a bishop, rook or queen along each line up to the first occupied square), on squares oriented as group 1, without the king bucket or the block. Not features: a king as the victim, the perspective's own king as the attacker, a pawn attacking a pawn (groups 3 and 4). A mutual attack between two pieces is one feature. At most 248 active rows
  3. **Feature Group 3**: Touching pawns (1,575): for each two by two squares of ranks 2 to 7 (35, by the lower left square, oriented as group 1) in which a pawn defends or attacks another, the exact pawns on the four squares (45 contents). Two pawns touch when one stands diagonally next to the other, unless the lower one is the enemy's and the upper one the view's own, which have passed each other. No row where none touch. feature = 45 x (7 x (rank - 2) + file) + kind, by the lower left square's rank and its file (0 for a). The kinds are the 45 contents in ascending order, each content the number lower left + 3 x lower right + 9 x upper left + 27 x upper right, with 0 for no pawn, 1 for an own one and 2 for an enemy's. The rows follow group 6 in the table, and the 1,488 rows behind group 2 that V8 had for pairs of pawns are not in use
  4. **Feature Group 4**: Pawn shapes (39,117): for each of the six windows of three neighbouring files (a to c up to f to h, oriented as group 1), the exact squares of both sides' pawns on ranks 2 to 7. 37,821 rows are the shapes of the network's vocabulary. Any other shape has a coarse row (1,296): the window (6) x what stands on each of its three files (6: no pawn, own pawns, enemy pawns, and with both a pair locked head on, some still to meet, or all past each other). Always 6 active rows
  5. **Feature Group 5**: Balance (16,279): each side's knights, bishops and rooks (up to 2 of each) and queens (none or some), whether two single bishops run on opposite colours, each side's pawns on either half of the board (up to 4) and its passed pawns (up to 2), where the vocabulary has it. Else the same pieces with each side's number of pawns and whether one half of the board has none, else one last row. Always 1 active row
  6. **Feature Group 6**: Passed pawns (10,368), one row for each on its fifth rank or further: whose it is (2) x its rank (3) x its file's distance from the edge (4) x its next square (4: free, free but attacked by the enemy, held by an own piece, held by an enemy piece) x whether the enemy attacks the queening square (2) x the enemy king's distance to that square (6) x the own king's to the next square (3) x the enemy's force (3: pawns alone, minor pieces, a rook or queen). At most 16 active rows
- **Perspective Symmetry**: Dual Perspective (`side-to-move` / `other-side`)

---

### 3. Perspective Accumulator Subnet
- **Input Dimension**: `[73728]` + `[123299]` (Sparse boolean)
- **Output Dimension**: `[2048]` (Combined `[1024]` side-to-move + `[1024]` other side)
- **Layer Breakdown**:
  - `Sparse Linear (piece-squares)`: Input `[73728]` (three blocks of `[24576]`) to Output `[1024]` per perspective | Weights: `FP<i8, x90>`, Bias: `FP<i32, x90>` (one bias for every block)
  - `Sparse Linear (relations and groups 3 to 6)`: Input `[123299]` to Output `[256]` per perspective | Weights: `FP<i8, x90>`, no bias
  - `Window`: each of the two sums is kept in 8 bits, so it comes round modulo 256. What it stands for is the one number with that remainder from `TOP - 256` to `TOP - 1`, with `TOP` 117 for the piece-squares and 125 for the relations (both named by the file, together at most 257)
  - `Combination`: lanes `0..255`: `psq + rel` on the x90 grid, where nothing comes round any more, and lanes `256..1023`: `psq`
  - `Activation`: SCReLU `clamp(in, 0, 1)^2` after the stm / nstm concatenation, requantized to `u8`: `(c * c + 32) >> 6` for a lane of `c` steps from 0 to 90 (x126.5625)

---

### 4. Subnet Selection & Bucketing Logic
- **Routing Factor**: Piece count (men on the board, kings included), twice: the feature layer's phase block and the output bucket
- **Bucket Selection Logic**: phase block `0` for 26 or more men, `1` for 13 to 25, `2` for 12 or fewer. Output bucket `Index = (piece_count - 1) * 8 / 32` (2-4, 5-8, ..., 29-32 men)
- **Number of Buckets**: `3` phase blocks of the piece-square table and `8` output buckets, each holding a value tail
- **Combined Perspective State**: Concatenated `[2048]` tensor fed into the selected bucket's value tail

---

### 5. Main Subnet Architecture

Value tail (per bucket, every evaluation):

| Layer Index | Layer Type | Input Shape | Output Shape | Activation / Operation | Fixed-Point Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L2** | Dense Linear | `[2048]` | `[8]` | SCReLU `clamp(in, 0, 1)^2`, requantized to `u8` (x127) | `i8` weights (one scale per row), `f32` bias |
| **L3** | Dense Linear | `[8]` | `[32]` | SCReLU `clamp(in, 0, 1)^2`, requantized to `u8` (x127) | `i8` weights (one scale per row), `f32` bias |
| **Out** | Dense Linear | `[32]` | `[1]` | None | `i8` weights (own scale), `f32` bias |

---

### 6. Output Conversion & Post-Processing
- **Perspective Average Shortcut**: None
- **Output Addition**: None
- **Final Rescaling Formula**:
  $$
  \text{Value} = \text{round}(out \times 300)
  $$
- **Final Return Type**: Signed Integer (`int32`) / Centipawns, side-to-move relative

---

### 7. Dataflow Execution Diagram (Text Pipeline)

```text
[ Board State ] ──► phase block p by the men on the board: 0 for 26 or more, 1 for 13 to 25, 2 for 12 or fewer
│
├──► Side-To-Move Perspective ──┬──► Piece-squares: [73728 -> 1024], block p, 8 bits, window 117 ───┐
│                               └──► Relations and groups 3 to 6:             [123299 -> 256]     │
│                                    8 bits, window 125 ──► + lanes 0..255 ─────────────────────────┤
│                                                                                                  ├─► Accumulator [2048]
└──► Opponent Perspective ──────┬──► Piece-squares: [73728 -> 1024], block p, 8 bits, window 117 ───┤         │
                                └──► Relations and groups 3 to 6:             [123299 -> 256]     │         │
                                     8 bits, window 125 ──► + lanes 0..255 ─────────────────────────┘         │
                                                                                                             ▼
                                                                                              SCReLU clamp(0,1)^2 -> u8
                                                                                                             │
                                                                                                 Bucket Routing Logic
                                                                                              (piece_count - 1) * 8 / 32
                                                                                                             │
                                                                                                             ▼
                                                                                               [ Value tail, bucket b ]
                                                                                                             │
                                                                                                      Dense Linear (8)
                                                                                                             │
                                                                                                     SCReLU clamp(0,1)^2
                                                                                                             │
                                                                                                     Dense Linear (32)
                                                                                                             │
                                                                                                     SCReLU clamp(0,1)^2
                                                                                                             │
                                                                                                     Dense Linear (1)
                                                                                                             │
                                                                                                       x 300 -> int32
                                                                                                             │
                                                                                                             ▼
                                                                                                 [ Evaluation Output ]
```

---

## The template

A new architecture's section, after the last one (its title is the version and the network name, as
`V5-GEN768T`):

````markdown
## V<N>-<NETWORK NAME>
### 1. General Metadata
- **Network Name**: [e.g., SFNNv16]
- **Target Engine / Application**: [e.g., Stockfish 16+]
- **Primary Use Case**: [e.g., Chess Position Evaluation]
- **Weight Quantization Scheme**: [e.g., QAT (Quantization Aware Training)]
- **Internal Output Scale**: [e.g., int64 evaluation units]

---

### 2. Input Features & Transformer Layer
- **Feature Set Name**: [e.g., HalfKAv2_hm + FullThreats + 2P Wide]
- **Input Feature Dimension**: `[N]` (Sparse boolean vector)
- **Feature Breakdown**:
  1. **Feature Group 1**: [Description & index size, e.g., King square + piece square]
  2. **Feature Group 2**: [Description & index size, e.g., Attack threat pairs]
- **Perspective Symmetry**: Dual Perspective (`side-to-move` / `other-side`)

---

### 3. Perspective Accumulator Subnet
- **Input Dimension**: `[N]` (Sparse boolean)
- **Output Dimension**: `[1024]` (Combined `[512]` "our" + `[512]` "their")
- **Layer Breakdown**:
  - `Sparse Linear`: Input `[N]` to Output `[1024]` | Weights: `FP<i16, 256>`, Bias: `FP<i16, 256>`
  - `Activation`: ClippedReLU `clamp(in, 0, 255/256)`
  - `Element-wise Multiply`: Output `[512]` = `a[512] * b[512]`

---

### 4. Subnet Selection & Bucketing Logic
- **Routing Factor**: [e.g., Material count / Piece count]
- **Bucket Selection Logic**: `Index = (piece_count - 1) / 4`
- **Number of Buckets**: `8` (Main Subnets `0` through `7`)
- **Combined Perspective State**: Concatenated `[1024]` tensor fed into selected Main Subnet

---

### 5. Main Subnet Architecture

| Layer Index | Layer Type | Input Shape | Output Shape | Activation / Operation | Fixed-Point Type |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **L1** | Dense Linear | `[1024]` | `[32]` | None | `FP<i32, 128*64>` |
| **L2** | Parallel Activations | `[32]` | `[64]` | SqrClippedReLU `[32]` + ClippedReLU `[32]` | `FP<i16, 125>` |
| **L3** | Dense Linear | `[64]` | `[32]` | None | `FP<i32, 128*64>` |
| **L4** | Parallel Activations | `[32]` | `[128]` | SqrClippedReLU `[32]` + ClippedReLU `[32]` | `FP<i16, 125>` |
| **L5** | Dot Product | `[128]` | `[1]` | Output Dot Product with Weights | `FP<i32, 128*125>` |

---

### 6. Output Conversion & Post-Processing
- **Perspective Average Shortcut**: `out = (our[8] - their[8]) / 2`
- **Output Addition**: Main Subnet Output + Perspective Average Offset
- **Final Rescaling Formula**:
  $$
  \text{Value} = \frac{\text{int64}(in) \times \text{Multiplier}}{\text{Denominator}}
  $$
- **Final Return Type**: Signed Integer (`int64`) / Centipawns

---

### 7. Dataflow Execution Diagram (Text Pipeline)

```text
[ Board State ]
│
├──► Side-To-Move Perspective ──► Sparse Linear ──► ClippedReLU ──┐
│                                                                 ├─► Accumulator [1024]
└──► Opponent Perspective    ──► Sparse Linear ──► ClippedReLU ──┘         │
                                                                          ▼
                                                              Bucket Routing Logic
                                                              (piece_count - 1) / 4
                                                                          │
                          ┌───────────────────────────────────────────────┴───────────────────────────────────────────────┐
                          ▼                                                                                               ▼
                    [ Main Subnet 0 ]                                                                                 [ Main Subnet 7 ]
                          │                                                                                               │
                    Dense Linear (32)                                                                                 Dense Linear (32)
                          │                                                                                               │
              SqrClippedReLU / ClippedReLU                                                                    SqrClippedReLU / ClippedReLU
                          │                                                                                               │
                    Dense Linear (32)                                                                                 Dense Linear (32)
                          │                                                                                               │
              SqrClippedReLU / ClippedReLU                                                                    SqrClippedReLU / ClippedReLU
                          │                                                                                               │
                    Dot Product (1)                                                                                   Dot Product (1)
                          └───────────────────────────────────────────────┬───────────────────────────────────────────────┘
                                                                          │
                                                                          ▼
                                                              + Perspective Offset
                                                                          │
                                                                          ▼
                                                              Rescaling / int64
                                                                          │
                                                                          ▼
                                                              [ Evaluation Output ]
```
````
