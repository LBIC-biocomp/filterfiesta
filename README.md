# FilterFiesta 🎉

Welcome to FilterFiesta, the ultimate tool to rescore and filter your docked ligands and turn your molecular docking results into a grand fiesta of refined and selected poses! 🎊

## 🎈 Filters That Join the Party:

Filters are applied in the order below. Each step is logged, so you can see exactly how many molecules each filter removed.

- **Docking Score**: Set the mood with a docking score cutoff! Only the molecules with the best scores get VIP access to the fiesta (lower score = better, comparison is strict: `score < cutoff`). Let the high scorers shine on the dance floor! 🌟💫
- **Pose Coherence**: For those with multiple poses per molecule, evaluate the in-group RMSD and use it as a filter. This ensures your party guests (poses) are in harmony and hitting the right notes! The best-scoring pose is kept as the representative of each molecule. 🎵
- **PLIF Filter**: Shake up your poses by scoring them based on a selection of residue-ligand interactions. Each pose's interaction fingerprint is compared (Jaccard index) with a reference fingerprint built from your list of binding residues.
- **Clustering**: Get your molecules to dance together by clustering them based on their fingerprints. With Butina clustering at a given threshold, we select only one representative per cluster to keep the party smooth and exclusive. 💃

> Internally the order is: molecule matching → RMSD → docking score → PLIF → clustering → output.


## 📥 Installation

Installation steps tested with Python 3.9 ✅, 3.10 ✅, 3.11 ❌

To install FilterFiesta in a virtual environment, follow these steps:

```bash
git clone https://github.com/LBIC-biocomp/filterfiesta
cd filterfiesta
python -m venv venv
source venv/bin/activate
pip install six
pip install .
```

## 📜 How To Get Started:

Prepare:
- Receptor(s) in PDB format
- Docked molecules in SDF format
- Scores in tabular format (`.csv` or `.txt`)
- A list of relevant binding residues for the PLIF filter

**Important:** the *n*-th file given to `-d`, `-s` and `-r` must belong to the same docking run. Provide the same number of files for each option, in the same order.

### Input requirements

- The score table must contain a column with the molecule title (`-t`) and a column with the docking score (`-c`).
- Every molecule in the SDF must have a title (by default the SDF title line, otherwise the property given by `--sdf_title_property`) and a score property (by default named like the score column, otherwise `--sdf_score_property`).
- Titles **and** scores must match between the table and the SDF. They are compared exactly, so both files should contain the same values with the same rounding. If they do not, the run stops with `Title columns not matching.` or `Score columns not matching.`
- Residue labels in the PLIF reference file are matched against the residues of the receptor PDB files (single-character chain ID, 3-letter residue name).

For the PLIF filter, prepare a text file with one residue per line in `Chain:ResidueName+Number` format (residue name must be 3-letter long):

```
X:SER441
X:HID296
X:ASP345
X:ASP435
X:GLN438
X:GLY439
```

### Basic example

Filter results from four virtual screenings on four distinct receptors. Values are tab-separated, score cutoff is -1, RMSD cutoff is 1, and the PLIF filter keeps any molecule with at least one interaction compatible with the reference (cutoff 0):

```bash
filterfiesta -s receptor1_scores.txt receptor2_scores.txt receptor3_scores.txt receptor4_scores.txt \
             -d receptor1_library.sdf receptor2_library.sdf receptor3_library.sdf receptor4_library.sdf \
             -r receptor1.pdb receptor2.pdb receptor3.pdb receptor4.pdb \
             -t "Title" -c "Docking Score" \
             -sep $'\t' \
             --rmsd_cutoff 1 --score_cutoff -1 \
             --residues_reference reference.txt --plif_cutoff 0 \
             --output_suffix mix
```

> In bash, a tab separator must be written as `$'\t'`; a plain `\t` is passed to the program as the letter `t`.

### The PLIF filter in detail (`--residues_reference`, `--plif_cutoff`)

For every residue, 8 interaction types are encoded: van der Waals (`VDW`), aromatic face-to-face (`AR-FF`) and edge-to-face (`AR-EF`), hydrogen-bond donor (`HBD`) and acceptor (`HBA`), positive (`I+`) and negative (`I-`) ionic, and metal (`ME`). Fingerprints cover the union of the residues of all receptors used, so poses docked on different receptors can be compared.

The reference fingerprint has **all** interaction types of **all** listed residues switched on. The Jaccard index between a pose and the reference is added to the output table in a column named after the reference file (`reference.txt` → `reference similarity`). Because the Jaccard index divides by the union of the two fingerprints, interactions with residues *not* in your list also lower the score, and the maximum of 1 is rarely reached when many residues are listed. Choose `--plif_cutoff` accordingly:

| `--plif_cutoff` | Effect |
|---|---|
| `-1` | Filter disabled (all molecules kept, similarity still reported) |
| `0` (default) | Keep molecules sharing at least one interaction with the reference |
| close to `1` | Keep only molecules matching the reference almost perfectly |

The comparison is strict (`similarity > cutoff`).

### OpenEye-style molecule names (`--name_key`)

If your molecules were named by an OpenEye application, titles typically follow the pattern `base_stereoisomerID_conformerID` (e.g. `output_529_1_55`, `Acetic acid.mol_1_1`). Use `--name_key` to parse this format: molecules are then grouped for RMSD calculation by `base_stereoisomerID`, correctly treating different stereoisomers as distinct molecules and ignoring the trailing conformer ID.

### Custom SDF properties (`--sdf_title_property`, `--sdf_score_property`)

By default the molecule title is read from the SDF title line (`_Name`) and the score from the SDF property named like the score column of the table. If your SDF stores them under other property names, give those names with `--sdf_title_property` and `--sdf_score_property`.

### Secondary grouping property (`--sdf_secondary_property`)

If different molecules in your SDF share the same title, provide a secondary SDF property (e.g. a generic name or database ID) via `--sdf_secondary_property`. Molecules are then grouped by both title and this property, preventing RMSD calculation across structurally different compounds.

### Clustering and output size (`--clustering_cutoff`, `--output_size`, `-cn`)

After filtering, molecules are clustered with the Butina algorithm using `--clustering_cutoff` (default 0.6). Only the centroid of each cluster is kept, and only for the `--output_size` largest clusters (default 500), so the output contains **at most** `--output_size` molecules (fewer if fewer clusters survive the filters).

Clustering is parallelised: `-cn` / `--cluster_n_workers` sets the number of parallel processes (default 4). Increase it on machines with more cores for large libraries.

### Saving all properties without filtering (`-sv`)

Use `-sv` / `--save_all` to skip filtering and instead produce an output table containing all measured properties (RMSD, PLIF similarity, etc.) for every molecule. Clustering is also skipped. Useful for inspection and threshold selection before committing to a filtered run.

> Note: `-sv` always writes a single grouped output and is currently meant to be used with a single input file. With several inputs, only the first would be written; run it once per input instead.

### Per-file output (`-split`)

By default, molecules from all input files are pooled before clustering and a single grouped output is produced. Use `-split` to instead produce one independent output per input file.

## 📦 Output

All outputs are written to the current working directory. For each run you get:

| File | Content |
|---|---|
| `*.csv` | One row per selected molecule with all computed properties (score, RMSD, PLIF similarity, receptor, cluster number, ...) |
| `*.sdf` | The selected poses, in the same order as the CSV, with explicit hydrogens added |
| `filterfiesta_<suffix>.log` | Run parameters, number of molecules in/out of every step, Jaccard statistics, timings and any error message |

File names depend on the mode (`<suffix>` is `--output_suffix`, default `selection_output`):

| Mode | Output names |
|---|---|
| Pooled, single input file | `filterfiesta_<suffix>.csv` / `.sdf` |
| Pooled, several input files (default) | `filterfiesta_grouped_<suffix>.csv` / `.sdf` |
| `-split` | `filterfiesta_<input name>_<suffix>.csv` / `.sdf`, one pair per input |

Existing results are **never overwritten**: if files with the same suffix already exist, a counter is appended (`<suffix>_1`, `<suffix>_2`, ...), and the log file gets the same counter.

## 🆘 Need Assistance?

```
filterfiesta -h
```

```
  -h, --help            show this help message and exit
  -d DOCKED_MOLECULES [DOCKED_MOLECULES ...], --docked_molecules DOCKED_MOLECULES [DOCKED_MOLECULES ...]
                        File(s) containing docked molecules. Defaults to 'docked_molecules.sdf'.
  -s DOCKED_SCORES [DOCKED_SCORES ...], --docked_scores DOCKED_SCORES [DOCKED_SCORES ...]
                        File(s) containing docked scores. Defaults to 'docked_scores.csv'.
  -r RECEPTORS [RECEPTORS ...], --receptors RECEPTORS [RECEPTORS ...]
                        File(s) containing receptor structures. Defaults to 'receptor.pdb'.
  -t TITLE_COLUMN, --title_column TITLE_COLUMN
                        Name of the column containing molecule names in the CSV files.
  -c SCORE_COLUMN, --score_column SCORE_COLUMN
                        Name of the column containing the scores in the CSV files.
  --sdf_title_property SDF_TITLE_PROPERTY
                        SDF property containing the title of the conformer. Defaults to '_Name'.
  --sdf_secondary_property SDF_SECONDARY_PROPERTY
                        Optional secondary SDF property used as additional grouping key for RMSD
                        calculation. Only molecules matching on both title and this property are
                        grouped together.
  --name_key            If specified, molecule names are parsed as 'base_number1_number2' and
                        grouped by 'base_number1', treating number1 as stereoisomer ID and number2
                        as a conformer ID (default naming by OpenEye applications).
  --sdf_score_property SDF_SCORE_PROPERTY
                        SDF property containing the score of the conformer. Defaults to the
                        score_column if not set.
  --residues_reference RESIDUES_REFERENCE
                        File containing reference residues in the format
                        'chain:three-letter-residue and residue number'. Defaults to
                        'binding_residues.txt'.
  --rmsd_cutoff RMSD_CUTOFF
                        RMSD cutoff to retain molecule groups. Defaults to 1.0.
  --score_cutoff SCORE_CUTOFF
                        Score cutoff to retain molecule groups. Defaults to -12.
  --plif_cutoff PLIF_CUTOFF
                        Jaccard similarity cutoff (range 0-1) between protein-ligand interaction
                        fingerprint of the molecule and reference residues. -1 to deactivate the
                        filter, 0 keep molecules with at least one common interaction with
                        reference, 1 only molecules with a perfect match. Defaults to 0.
  --clustering_cutoff CLUSTERING_CUTOFF
                        Jaccard similarity cutoff (range 0-1) for Butina clustering. Defaults to 0.6.
  --output_size OUTPUT_SIZE
                        Number of molecules to save after filtering. Defaults to 500.
  -cn CLUSTER_N_WORKERS, --cluster_n_workers CLUSTER_N_WORKERS
                        Number of parallel processes for clustering. Defaults to 4.
  --output_suffix OUTPUT_SUFFIX
                        String to append to input names to obtain output names. Defaults to
                        'selection_output'.
  -sep SEPARATOR, --separator SEPARATOR
                        Separator used to load and convert the score files into dataframes.
  -split, --split       If specified, all filtered inputs are NOT grouped together before
                        clustering, resulting in a single output for each input file.
  -sv, --save_all       If specified, the input molecules are NOT filtered in the steps before
                        clustering, resulting in an additional output table containing all the
                        measured properties for all the molecules.
```

### Common errors

| Message | Likely cause |
|---|---|
| `Molecule N in file.sdf is missing the property tag '...'` | Wrong `--sdf_title_property` / `--sdf_score_property`, or a molecule without that property |
| `Title columns not matching.` / `Score columns not matching.` | Score table and SDF describe different molecules, or scores are rounded differently |
| `Unexpected residue format ...` | Residue labels not in `Chain:ResidueName+Number` format with a single-character chain ID |
| `The reference vector length must match the number of columns in the fingerprint ...` | A residue in the reference file is not present in any of the receptors |

## 🎉 Let's Get This Party Started!

With FilterFiesta, your molecular docking results will not only be filtered but will dance into a new level of refinement. So, get your data ready and let the fiesta begin! 🎊