#!/usr/bin/env python3
"""
FilterFiesta: rescoring and filtering of docked ligand poses.

FilterFiesta takes one or more docking runs (SDF poses + a score table +
receptor PDB) and reduces them to a small, diverse set of high-quality
molecules by applying, in order, the following steps:

1. **Molecule matching**  - the rows of each score table are matched to the
   molecules/poses stored in the corresponding SDF file.
2. **Pose coherence (RMSD)** - for molecules with several docked poses, the
   in-group RMSD is computed and molecules whose poses are not coherent
   (RMSD above ``--rmsd_cutoff``) are discarded. The best-scoring pose is
   kept as the representative of each molecule.
3. **Docking score** - molecules with a score not lower than
   ``--score_cutoff`` are discarded (lower score = better).
4. **PLIF** - a protein-ligand interaction fingerprint (PLIF) is computed for
   each remaining pose and compared (Jaccard index) with a reference
   fingerprint built from a user-provided list of binding residues.
   Molecules with similarity <= ``--plif_cutoff`` are discarded.
5. **Clustering** - the survivors are clustered (Butina algorithm on
   fingerprints) and only the centroids of the ``--output_size`` largest
   clusters are saved.

Outputs (written to the current working directory) are, for each run, a CSV
table with all computed properties, an SDF file with the selected poses
(explicit hydrogens added) and a plain-text log file. Existing outputs are
never overwritten: a numeric suffix (``_1``, ``_2``, ...) is appended instead.

Typical usage
-------------
>>> filterfiesta -s scores.csv -d poses.sdf -r receptor.pdb \\
...              -t "Title" -c "Docking Score" \\
...              --residues_reference binding_residues.txt

Run ``filterfiesta -h`` for the full list of options.

Notes
-----
* The *n*-th entry of ``--docked_molecules``, ``--docked_scores`` and
  ``--receptors`` must all refer to the same docking run.
* Score tables and SDF files must describe the same molecules: titles and
  scores are compared exactly during step 1, and a mismatch aborts the run.
"""

import argparse
import pandas as pd
from rdkit import Chem
import time
import re
from pathlib import Path
from filterfiesta.fingerprints import Fingerprint
from filterfiesta.cluster import Cluster
from filterfiesta.pose_similarity import Similarity


class RunLogger:
    """
    Line-buffered, human-readable log file for a single FilterFiesta run.

    The log records the run parameters, the number of molecules entering and
    leaving each filtering step, timings, and any error that aborts the run.
    It is written next to the other outputs as
    ``filterfiesta_<output_suffix><run_counter>.log``.

    Parameters
    ----------
    output_suffix : str
        Suffix identifying the run (see ``--output_suffix``).
    run_counter : str, optional
        Disambiguating suffix (``""``, ``"_1"``, ``"_2"``, ...) used to avoid
        overwriting the outputs of previous runs. See `_get_run_counter`.

    Attributes
    ----------
    path : pathlib.Path
        Location of the log file.
    run_start : float
        Wall-clock time (``time.time()``) at which the logger was created;
        used to report the total run time on `close`.
    """

    def __init__(self, output_suffix, run_counter=""):
        self.path = Path(f"filterfiesta_{output_suffix}{run_counter}.log")
        self.run_start = time.time()
        self._file = open(self.path, "w", buffering=1)  # buffering=1 = line buffering
        self._file.write(f"Log started: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        print(f"Logging to {self.path}")

    def _header(self, title):
        """Write a prominent section header (used for each pipeline step)."""
        bar = "=" * 60
        self._write(f"\n{bar}\n  {title}\n{bar}")

    def _subheader(self, title):
        """Write a minor sub-section header."""
        self._write(f"\n--- {title} ---")

    def add(self, text):
        """Append a line of text to the log."""
        self._write(text)

    def _write(self, text):
        """Write ``text`` followed by a newline to the log file."""
        self._file.write(text + "\n")

    def close(self):
        """Write the total elapsed run time and close the log file."""
        total = int(time.time() - self.run_start)
        self._write(f"\n{'='*60}")
        self._write(f"  Total run time: {total} seconds")
        self._write(f"{'='*60}")
        self._file.close()


def create_parser():
    """
    Define and parse the command-line interface.

    Returns
    -------
    argparse.Namespace
        Parsed arguments. See ``filterfiesta -h`` for the description of each
        option.

    Notes
    -----
    Despite its name, this function also calls ``parse_args()`` and therefore
    returns the parsed arguments rather than the parser itself.
    """
    parser = argparse.ArgumentParser(description="Filter docked molecules based on various parameters.")

    # ---- Input files -------------------------------------------------------
    parser.add_argument(
        "-d", "--docked_molecules",
        nargs="+",
        default=["docked_molecules.sdf"],
        help="File(s) containing docked molecules. Defaults to 'docked_molecules.sdf'."
    )
    parser.add_argument(
        "-s", "--docked_scores",
        nargs="+",
        default=["docked_scores.csv"],
        help="File(s) containing docked scores. Defaults to 'docked_scores.csv'."
    )
    parser.add_argument(
        "-r", "--receptors",
        nargs="+",
        default=["receptor.pdb"],
        help="File(s) containing receptor structures. Defaults to 'receptor.pdb'."
    )

    # ---- Column / property names ------------------------------------------
    parser.add_argument(
        "-t", "--title_column",
        required=True,
        help="Name of the column containing molecule names in the CSV files."
    )
    parser.add_argument(
        "-c", "--score_column",
        required=True,
        help="Name of the column containing the scores in the CSV files."
    )
    parser.add_argument(
        "--sdf_title_property",
        default="_Name",
        help="SDF property containing the title of the conformer. Defaults to '_Name'."
    )
    parser.add_argument(
        "--sdf_secondary_property",
        default=None,
        help="Optional secondary SDF property used as additional grouping key for RMSD calculation. "
            "Only molecules matching on both title and this property are grouped together."
    )
    parser.add_argument(
        "--name_key",
        action="store_true",
        default=False,
        help="If specified, molecule names are parsed as 'base_number1_number2' and grouped by 'base_number1', treating number1 as stereoisomer ID and number2 as a conformer ID (default naming by OpenEye applications)."
    )
    parser.add_argument(
        "--sdf_score_property",
        default=None,
        help="SDF property containing the score of the conformer. Defaults to the score_column if not set."
    )

    # ---- PLIF reference ----------------------------------------------------
    parser.add_argument(
        "--residues_reference",
        default="binding_residues.txt",
        help="File containing reference residues in the format 'chain:three-letter-residue and residue number'. Defaults to 'binding_residues.txt'."
    )

    # ---- Filter thresholds -------------------------------------------------
    parser.add_argument(
        "--rmsd_cutoff",
        type=float,
        default=1.0,
        help="RMSD cutoff to retain molecule groups. Defaults to 1.0."
    )
    parser.add_argument(
        "--score_cutoff",
        type=float,
        default=-12.0,
        help="Score cutoff to retain molecule groups. Defaults to -12."
    )
    parser.add_argument(
        "--plif_cutoff",
        type=float,
        default=0.0,
        help="Jaccard similarity cutoff (range 0-1) between protein-ligand interaction fingerprint of the molecule and reference residues. \
        -1 to deactivate the filter, 0 keep molecules with at least one common interaction with reference, 1 only molecules with a perfect match. Defaults to 0."
    )
    parser.add_argument(
        "--clustering_cutoff",
        type=float,
        default=0.6,
        help="Jaccard similarity cutoff (range 0-1) for Butina clustering. Defaults to 0.6."
    )

    # ---- Output / performance ---------------------------------------------
    parser.add_argument(
        "--output_size",
        type=int,
        default=500,
        help="Number of molecules to save after filtering. Defaults to 500."
    )
    parser.add_argument(
        "-cn", "--cluster_n_workers",
        type=int,
        default=4,
        help="Number of parallel processes for clustering. Defaults to 4."
    )
    parser.add_argument(
        "--output_suffix",
        default="selection_output",
        help="String to append to input names to obtain output names. Defaults to 'selection_output'."
    )
    parser.add_argument(
        "-sep","--separator",
        default=",",
        help="Separator used to load and convert the score files into dataframes."
    )

    # ---- Run modes ---------------------------------------------------------
    parser.add_argument(
        "-split","--split",
        action="store_true",
        help="If specified, all filtered inputs are NOT grouped together before clustering, resulting in a single output for each input file."
    )

    parser.add_argument(
        "-sv","--save_all",
        action="store_true",
        help="If specified, the input molecules are NOT filtered in the steps before clustering, resulting in an additional output table containing all the measured properties for all the molecules."
    )


    args = parser.parse_args()
    return args


def _extract_name_key(title: str) -> str:
    """
    Strip the trailing conformer ID from an OpenEye-style molecule title.

    OpenEye applications name poses ``<base>_<stereoisomerID>_<conformerID>``.
    This returns ``<base>_<stereoisomerID>`` so that all conformers of the
    same stereoisomer share a key, while different stereoisomers stay distinct.

    Parameters
    ----------
    title : str
        Molecule title, e.g. ``"output_529_1_55"``.

    Returns
    -------
    str
        ``"output_529_1"`` for the example above. Titles that do not end in
        ``_<digits>_<digits>`` are returned unchanged.
    """
    m = re.match(r'^(.*?)_(\d+)_(\d+)$', title)
    return f"{m.group(1)}_{m.group(2)}" if m else title


def match_molecule_order(input_score_dfs, docked_molecules, receptors,
                         title_column, score_column, sdf_molecule_name,
                         sdf_score_property, log, secondary_property=None,
                         name_key=False):
    """
    STEP 1: match each row of a score table to its molecule in the SDF file.

    Score tables and SDF files are not guaranteed to list molecules in the
    same order. For every (score table, SDF, receptor) triplet this function:

    1. reads titles and scores (and optionally the secondary property)
       directly from the SDF text, without building RDKit molecules;
    2. sorts both the score table and the SDF-derived table by title and then
       by score (ascending), so that within a group of poses the best-scoring
       one comes first;
    3. checks that the sorted titles and scores are identical in the two
       tables, raising ``ValueError`` otherwise;
    4. stores in the score table a ``"Supplier order"`` column holding, for
       each row, the index of the matching molecule in the SDF, so that
       ``supplier[row["Supplier order"]]`` returns the correct pose.

    Parameters
    ----------
    input_score_dfs : list of pandas.DataFrame
        One score table per docking run.
    docked_molecules : list of str
        Paths to the SDF files, in the same order as ``input_score_dfs``.
    receptors : list of str
        Paths to the receptor PDB files, in the same order. The file name
        without ``.pdb`` is stored in a new ``"Receptor"`` column.
    title_column : str
        Column of the score tables holding molecule titles.
    score_column : str
        Column of the score tables holding docking scores.
    sdf_molecule_name : str
        SDF property holding the title. The special value ``"_Name"`` means
        the first line (title line) of each SDF record.
    sdf_score_property : str
        SDF property holding the docking score.
    log : RunLogger
        Logger used to record the outcome of this step.
    secondary_property : str, optional
        SDF property used as an additional grouping key. It is copied into
        the score table.
    name_key : bool, optional
        If True, add a ``"Title Key"`` column obtained with
        `_extract_name_key` (used later for grouping conformers).

    Returns
    -------
    new_score_dfs : list of pandas.DataFrame
        Sorted score tables with the added columns ``"Supplier order"``,
        ``"Receptor"`` and, if requested, the secondary property and
        ``"Title Key"``.
    supplier_lengths : list of int
        Number of molecules found in each SDF file (needed to offset indices
        when the inputs are later pooled).

    Raises
    ------
    ValueError
        If an SDF record lacks the title or score property, or if titles or
        scores in the SDF and in the score table do not match exactly.

    Notes
    -----
    Scores are compared as floats with exact equality, so the CSV and SDF
    must contain the same numerical values (same rounding).
    """
    log._header("STEP 1 — MOLECULE MATCHING")

    new_score_dfs = []
    supplier_lengths = []
    start_time = time.time()
    print("Party planners are checking the molecule list…")

    # Match the order of score dataframes and suppliers, add receptor column
    for score_df, docked_molecule, rec in zip(input_score_dfs,docked_molecules, receptors):
        # Sort score dataframe by title and then by score, the latter ensures the best scoring conformer of each group is always the first
        score_df = score_df.sort_values(by=[title_column, score_column], ascending=True, ignore_index=True)

        # Create a dataframe containing titles and scores properties from the sdf
        df = pd.DataFrame()
        titles = []
        scores = []
        secondary_values = []
        mol_index = 0
        mol_count = 0
        start_time = time.time()

        found_title = False
        found_property = False
        new_molecule=True

        # Parse the SDF as plain text (much faster than building RDKit molecules).
        # Each record ends with a "$$$$" line; property values follow a "> <NAME>" line.
        with open(docked_molecule, "r") as file:
            for line in file:
                # The title line is the first line of each SDF record
                if new_molecule and (sdf_molecule_name=="_Name"):
                    titles.append(line.strip())
                    found_title = True
                    new_molecule=False
                elif line.strip() == "> <"+sdf_molecule_name+">":
                    titles.append(next(file).strip())
                    found_title = True

                if secondary_property and line.strip() == f"> <{secondary_property}>":
                    secondary_values.append(next(file).strip())

                if line.strip() == "> <"+sdf_score_property+">":
                    scores.append(float(next(file).strip()))
                    found_property = True

                # End of record: verify that the required properties were found
                if line.strip() == "$$$$":
                    if not found_title:
                        raise ValueError(
                            f"Molecule {mol_index} in {docked_molecule} is missing "
                            f"the property tag '{sdf_molecule_name}'. "
                            f"Check --sdf_title_property is set correctly."
                        )
                    if not found_property:
                        raise ValueError(
                            f"Molecule {mol_index} in {docked_molecule} is missing "
                            f"the property tag '{sdf_score_property}'. "
                            f"Check --sdf_score_property is set correctly."
                        )

                    mol_index += 1
                    mol_count += 1
                    found_title = False
                    found_property = False
                    new_molecule=True
        supplier_lengths.append(mol_count)

        df[title_column] = titles
        df[score_column] = scores
        if secondary_property:
            df[secondary_property] = secondary_values
        if name_key:
            df["Title Key"] = df[title_column].apply(_extract_name_key)
            score_df["Title Key"] = score_df[title_column].apply(_extract_name_key)

        # Sort dataframe of sdf properties, the index is not updated as it reflects the real order of molecules in the sdf
        df = df.sort_values(by=[title_column, score_column], ascending=True)

        # Check if the two dataframe match
        if score_df[title_column].to_list() != df[title_column].to_list():
            raise ValueError("Title columns not matching.")

        if score_df[score_column].to_list() != df[score_column].to_list():
            raise ValueError("Score columns not matching.")

        # Add column to score dataframe with the index of sdf properties, which represent the correct order with which to sample the supplier to match the score df
        score_df["Supplier order"] = df.index
        if secondary_property:
            score_df[secondary_property] = df[secondary_property].values

        log.add(f"  {docked_molecule}: {len(score_df)} molecules matched")

        # Add column with receptor name to score dataframe
        rec_name = rec.replace(".pdb","")
        score_df = score_df.assign(Receptor=rec_name)

        new_score_dfs.append(score_df)
    print("Molecules perfectly lined up!")
    print("--- Done. %s seconds ---" % int(time.time() - start_time))

    log.add(f"Completed in {int(time.time() - start_time)} seconds")
    return new_score_dfs, supplier_lengths


def average_conformer_rmsd(input_score_dfs, suppliers, docked_molecules,
                           title_column, score_column, rmsd_cutoff,
                           filter, log, secondary_property=None,
                           name_key=False):
    """
    STEP 2: pose-coherence filter based on the in-group RMSD of poses.

    Poses are grouped by molecule (by title, by ``"Title Key"`` if
    ``name_key`` is set, and additionally by ``secondary_property`` if given).
    For each group the average RMSD between poses is computed through
    `filterfiesta.pose_similarity.Similarity`. Each group is then collapsed
    to a single row (the best-scoring pose), and, if ``filter`` is True,
    groups whose RMSD exceeds ``rmsd_cutoff`` are removed.

    Parameters
    ----------
    input_score_dfs : list of pandas.DataFrame
        Score tables returned by `match_molecule_order`.
    suppliers : list of rdkit.Chem.SDMolSupplier
        Suppliers of the docked poses, in the same order as the tables.
    docked_molecules : list of str
        SDF file names (used for logging only).
    title_column : str
        Column holding molecule titles.
    score_column : str
        Column holding docking scores; used to pick the best pose per group.
    rmsd_cutoff : float
        Maximum accepted in-group RMSD (same unit as the coordinates, Å).
    filter : bool
        If False the RMSD is computed and reported but no molecule is removed
        (used by ``--save_all``).
    log : RunLogger
        Logger used to record the outcome of this step.
    secondary_property : str, optional
        Additional grouping column (see ``--sdf_secondary_property``).
    name_key : bool, optional
        If True, group by ``"Title Key"`` instead of the raw title.

    Returns
    -------
    list of pandas.DataFrame
        One table per input, with one row per unique molecule and the RMSD
        information added by ``Similarity.writeBestScore``.
    """
    log._header("STEP 2 — POSE COHERENCE (RMSD) FILTER")
    log.add(f"RMSD cutoff: {rmsd_cutoff} | Filter active: {filter}")
    start_time = time.time()
    print(f"\nCalculating average conformer RMSD...")

    new_score_dfs=[]
    grouping_column = "Title Key" if name_key else title_column

    for supplier, score_df, lig in zip(suppliers,input_score_dfs,docked_molecules):

        # Calculate average conformer RMSD
        f=Similarity(supplier,score_df)
        f.groupByName(name_column=grouping_column, secondary_column=secondary_property)

        grouped_scores = f.writeBestScore(score_column, grouping_column, secondary_column=secondary_property, cutoff=rmsd_cutoff, filter=filter)

        # update log
        n_in = len(score_df)
        n_out = len(grouped_scores)
        log.add(f"  {lig}: {n_in} poses in → {n_out} unique molecules retained "
                f"({'filter off' if not filter else f'{n_in - n_out} removed'})")

        # Update score dataframe
        new_score_dfs.append(grouped_scores)

    for supplier, score_df, lig in zip(suppliers,new_score_dfs,docked_molecules):
        print(f"{lig}... kept {len(score_df)} unique molecules.")

    print("--- Done. %s seconds ---" % int(time.time() - start_time))
    log.add(f"Completed in {int(time.time()- start_time)} seconds")
    return new_score_dfs


def docking_score_filter(input_dfs, suppliers, docked_molecules,
                         score_column, score_cutoff, filter, log):
    """
    STEP 3: keep only molecules with a docking score below a cutoff.

    The comparison is strict (``score < score_cutoff``) and assumes that
    *lower scores are better* (e.g. docking energies in kcal/mol).

    Parameters
    ----------
    input_dfs : list of pandas.DataFrame
        Tables returned by `average_conformer_rmsd`.
    suppliers : list of rdkit.Chem.SDMolSupplier
        Unused here; kept for a uniform signature across pipeline steps.
    docked_molecules : list of str
        SDF file names (used for logging only).
    score_column : str
        Column holding docking scores.
    score_cutoff : float
        Molecules with ``score >= score_cutoff`` are removed.
    filter : bool
        If False, no molecule is removed.
    log : RunLogger
        Logger used to record the outcome of this step.

    Returns
    -------
    list of pandas.DataFrame
        Filtered tables, one per input.
    """
    log._header("STEP 3 — DOCKING SCORE FILTER")
    log.add(f"Score cutoff: {score_cutoff} | Filter active: {filter}")
    start_time = time.time()
    new_score_dfs=[]
    print("\nIt's time for limbo!")
    print(f"Retaining molecules with score below {score_cutoff}:")

    for i, (lig, score_df, supplier) in enumerate(zip(docked_molecules, input_dfs, suppliers)):
        #filter based on selected score threshold
        if filter:
            score_df = score_df[(score_df[score_column] < score_cutoff)]
            # update log
        n_in = len(input_dfs[i])  # molecules coming in
        log.add(f"  {lig}: {n_in} in → {len(score_df)} passed "
                f"({'filter off' if not filter else f'{n_in - len(score_df)} removed'})")

        print(f"{lig}... {len(score_df)} passed.")

        new_score_dfs.append(score_df)

    print("--- Done. %s seconds ---\n\n" % int(time.time() - start_time))
    log.add(f"Completed in {int(time.time() - start_time)} seconds")
    return new_score_dfs


def _residue_sort_key(r):
    """
    Sorting key for fingerprint residue labels: the residue number.

    Parameters
    ----------
    r : str
        Residue label of the form ``"X:RES123-IA"``, where ``X`` is a
        single-character chain ID, ``RES`` the residue name, ``123`` the
        residue number and ``IA`` the interaction type.

    Returns
    -------
    int
        All digits found after the colon, read as a single integer.

    Raises
    ------
    ValueError
        If the label does not follow the expected format.
    """
    # Expected format: "X:RES123-IA" where X is a single-char chain
    parts = r.split(':')
    if len(parts) != 2 or len(parts[0]) != 1:
        raise ValueError(
            f"Unexpected residue format '{r}'. "
            f"Expected 'ChainID:ResidueName+Number-InteractionType' with a single-character chain ID."
        )
    return int(''.join(filter(str.isdigit, parts[1])))


def plif_filter(input_dfs, reference_file, plif_cutoff,
                receptors, suppliers, docked_molecules,
                filter, log):
    """
    STEP 4: filter molecules by similarity of their PLIF to a reference.

    A protein-ligand interaction fingerprint (PLIF) is computed for each
    pose. The fingerprint has one bit per (residue, interaction type) pair,
    with 8 interaction types per residue (``VDW``, ``AR-FF``, ``AR-EF``,
    ``HBD``, ``HBA``, ``I+``, ``I-``, ``ME``). The fingerprint columns are the
    union of the residues of *all* receptors, so that poses docked on
    different receptors are comparable.

    The reference fingerprint is built from ``reference_file``: every
    interaction type of every listed residue is set to 1. The Jaccard index
    between each pose fingerprint and this reference is stored in a column
    named after the reference file (``<file name without .txt> similarity``).
    Because the Jaccard index divides by the *union* of the two fingerprints,
    interactions made with residues outside the reference list lower the
    score.

    Parameters
    ----------
    input_dfs : list of pandas.DataFrame
        Tables returned by `docking_score_filter`.
    reference_file : str
        Text file with one residue per line in ``Chain:ResidueName+Number``
        format (e.g. ``X:SER441``). Residue names must be 3 letters long.
    plif_cutoff : float
        Molecules are kept if their similarity is strictly greater than this
        value. ``0`` keeps molecules sharing at least one interaction with the
        reference, ``-1`` keeps everything, values close to ``1`` demand an
        almost perfect match.
    receptors : list of str
        Receptor PDB files, in the same order as ``input_dfs``.
    suppliers : list of rdkit.Chem.SDMolSupplier
        Suppliers of the docked poses, in the same order.
    docked_molecules : list of str
        SDF file names (used for logging only).
    filter : bool
        If False, the similarity column is computed but no molecule removed.
    log : RunLogger
        Logger used to record the outcome of this step.

    Returns
    -------
    list of pandas.DataFrame
        Tables with the added similarity column, filtered if requested.

    Raises
    ------
    ValueError
        If a residue label has an unexpected format or if the reference
        vector and the fingerprint have a different number of columns (e.g.
        a reference residue is absent from every receptor).
    """
    log._header("STEP 4 — PLIF FILTER")
    log.add(f"PLIF cutoff: {plif_cutoff} | Filter active: {filter}")
    log.add(f"Reference file: {reference_file}")
    start_time = time.time()
    new_score_dfs = []
    pd.set_option('future.no_silent_downcasting', True)

    ref_residues=[reference_file]

    # get all residues from the used receptors
    all_residues=[]
    for rec, supplier, score_df in zip(receptors, suppliers, input_dfs):
        f=Fingerprint(rec,supplier,score_df)
        residues=f.get_residues()
        all_residues += residues

    # keep only unique residues and sort them by residue number
    unique_residues = list(set(all_residues))
    unique_residues.sort(key=_residue_sort_key)
    log.add(f"Unique residues across all receptors: {len(unique_residues)}")

    # Create an empty dataframe with the unique residues as columns, will be the template for the following ones
    empty_df = pd.DataFrame(columns=unique_residues) # !!! Add dictionary with datatype bool.
    empty_df = empty_df.astype(int)
    # Interaction types encoded for each residue (8 bits per residue)
    ia_types = ["VDW","AR-FF","AR-EF","HBD","HBA","I+","I-","ME",]

    # Create fingerprints
    for rec,lig,supplier,score_df in zip(receptors,docked_molecules,suppliers,input_dfs):
        print(f"Calculating fingerprint for {lig} ...")
        f=Fingerprint(rec,supplier,score_df)
        table=f.plif()

        print(f"Creating table")
        # Align this receptor's fingerprint to the common column set (missing residues -> 0)
        sorted_table = pd.concat([empty_df, table], ignore_index=True).fillna(0)

        # Create reference vectors and calculate Jaccard index
        for ref in ref_residues:
            print(f"Creating reference vectors...")
            # Read the original columns from the reference file
            residues_df = pd.read_csv(ref, header=None)[0]

            # Create a new DataFrame for the new columns
            residues_ia = []
            for col in residues_df:
                for ia in ia_types:
                    residues_ia.append(f"{col}-{ia}")

            # Initialize the new DataFrame with all values set to 1
            new_df = pd.DataFrame(1, index=[0], columns=residues_ia)

            # Concatenate with the empty DataFrame
            reference_vector = pd.concat([empty_df, new_df], ignore_index=True).fillna(0)

            # Check lengths
            if reference_vector.shape[1] != sorted_table.shape[1]:
                raise ValueError("The reference vector length must match the number of columns in the fingerprint, i.e., 8 time the number of residues")

            # Calculate fingerprint similarity to reference
            print(f"Calculating Jaccard index between {lig} and reference fingerprints  ...")
            similarity=f.calculate_jaccard(reference_vector, sorted_table)

            # update log
            log.add(f"  {lig} | ref {ref}: Jaccard scores — "
                    f"min={min(similarity):.3f}, max={max(similarity):.3f}, "
                    f"mean={sum(similarity)/len(similarity):.3f}")

            # Add fingerprint similarity column to score dataframe
            col_name = ref.split("/")[-1].replace(".txt"," similarity")
            score_df[col_name] = similarity

            # Select only molecules complying with the selected cutoff for the specific reference fingerprint
            # (strict inequality: a cutoff of 0 keeps molecules with at least one shared interaction)
            print(f"filtering based on {col_name}")
            if filter:
                score_df = score_df[(score_df[col_name]>plif_cutoff)]
                log.add(f"  {lig}: {len(score_df)} molecules passed PLIF filter")

            print(f"{lig}... {len(score_df)} passed.")
        new_score_dfs.append(score_df)

    print("--- Done. %s seconds ---\n\n" % int(time.time() - start_time))
    log.add(f"Completed in {int(time.time() - start_time)} seconds")
    return new_score_dfs


def cluster_filter(input_dfs, supplier_lengths, suppliers,
                   clustering_cutoff, clusters_to_save, cluster_n_workers,
                   grouped, log):
    """
    STEP 5: cluster the surviving molecules and keep cluster representatives.

    Molecules are clustered with the Butina algorithm
    (`filterfiesta.cluster.Cluster`) using ``clustering_cutoff``. Only the
    centroid of each cluster is retained, and only for the first
    ``clusters_to_save`` clusters (cluster numbers are expected to be ordered
    by decreasing population, i.e. the most populated clusters are kept).

    Parameters
    ----------
    input_dfs : list of pandas.DataFrame
        Tables returned by `plif_filter`.
    supplier_lengths : list of int
        Number of molecules in each SDF, used to shift ``"Supplier order"``
        indices when the inputs are pooled.
    suppliers : list of rdkit.Chem.SDMolSupplier
        Suppliers of the docked poses.
    clustering_cutoff : float
        Threshold passed to the Butina clustering (see ``--clustering_cutoff``).
    clusters_to_save : int
        Number of clusters (hence output molecules) to keep per output.
    cluster_n_workers : int
        Number of parallel processes used for clustering.
    grouped : bool
        If True, all inputs are pooled and clustered together, so molecules
        from different receptors/libraries compete for the same clusters. If
        False, each input is clustered independently.
    log : RunLogger
        Logger used to record the outcome of this step.

    Returns
    -------
    list of pandas.DataFrame
        One table per output (a single table when ``grouped``), with the
        added columns ``"Cluster number"`` and ``"Cluster centroid"``. When
        pooled, ``"Concatenated Supplier order"`` holds the index in the
        concatenated supplier and ``"Supplier order"`` is restored to the
        index in the original SDF.
    """
    log._header("STEP 5 — CLUSTERING")
    log.add(f"Clustering cutoff: {clustering_cutoff} | Grouped: {grouped} | Max clusters to save: {clusters_to_save}")
    start_time = time.time()
    print("Clustering molecules....")
    new_score_dfs = []

    if grouped:
        # Pool all inputs into one table and one supplier. Indices of every table after
        # the first are shifted by the number of molecules in the preceding SDF files;
        # the original index is kept so it can be restored after clustering.
        concatenated_dfs=input_dfs[0].copy()
        concatenated_dfs["Original Supplier order"] = concatenated_dfs["Supplier order"].map(int)

        for i in range(1,len(input_dfs)):
            df= input_dfs[i].copy()
            df["Original Supplier order"]=df["Supplier order"].map(int)
            df["Supplier order"]=df["Supplier order"] + sum(supplier_lengths[:i])
            concatenated_dfs=pd.concat([concatenated_dfs,df])

        new_supplier=[]

        for sup in suppliers:
            new_supplier+=list(sup)
        suppliers=[new_supplier]
        input_dfs=[concatenated_dfs]

    for supplier, score_df in zip(suppliers, input_dfs):
        c=Cluster(supplier, score_df)
        numbers, centroids=c.ButinaClustering(n_workers=cluster_n_workers, cutoff=clustering_cutoff)

        # update log
        n_clusters = len(set(numbers))
        n_centroids = int(sum(centroids))
        n_in = len(score_df)
        log.add(f"  Input molecules: {n_in} | Clusters found: {n_clusters} | Centroids: {n_centroids}")

        numbers = numbers.astype(int)
        centroids = centroids.astype(int)

        score_df = score_df.copy()

        score_df["Cluster number"] = numbers.astype(int)
        score_df["Cluster centroid"] = centroids.astype(int)

        # Save centroids from the `clusters_to_save` most populated clusters
        score_df = score_df[(score_df["Cluster centroid"] == 1)]
        score_df = score_df[(score_df["Cluster number"] < clusters_to_save)]

        # update log
        log.add(f"  Molecules saved (top {clusters_to_save} clusters): {len(score_df)}")

        # Pooled mode: keep the pooled index (needed to fetch molecules from the
        # concatenated supplier) and restore the per-file index in "Supplier order"
        if 'Original Supplier order' in score_df.columns:
            score_df['Concatenated Supplier order']=score_df['Supplier order']
            score_df['Supplier order']=score_df['Original Supplier order']
            score_df.drop('Original Supplier order',axis=1,inplace=True)
        new_score_dfs.append(score_df)

    print("--- Done. %s seconds ---\n\n" % int(time.time() - start_time))
    log.add(f"Completed in {int(time.time() - start_time)} seconds")
    return new_score_dfs


def _get_run_counter(output_suffix: str) -> str:
    """
    Find a suffix that avoids overwriting the outputs of previous runs.

    Looks in the current directory for log, CSV and SDF files produced with
    the same ``output_suffix``.

    Parameters
    ----------
    output_suffix : str
        Value of ``--output_suffix``.

    Returns
    -------
    str
        ``""`` if no previous output exists, otherwise ``"_1"``, ``"_2"``, ...
        (the first counter not yet in use).
    """
    def any_exists(counter):
        patterns = [
            f"filterfiesta_{output_suffix}{counter}.log",
            f"filterfiesta_grouped_{output_suffix}{counter}.csv",
            f"filterfiesta_grouped_{output_suffix}{counter}.sdf",
            f"*_{output_suffix}{counter}.csv",
            f"*_{output_suffix}{counter}.sdf",
        ]
        return any(
            f for pattern in patterns
            for f in Path().glob(pattern)
        )
    if not any_exists(""):
        return ""
    counter = 1

    while any_exists(f"_{counter}"):
        counter += 1

    return f"_{counter}"


def _write_output(df, supplier, csv_path, sdf_path, log):
    """
    Write one CSV table and the matching SDF file of selected molecules.

    The internal bookkeeping columns (``"Supplier order"`` and, if present,
    ``"Concatenated Supplier order"``) are used to fetch the molecules from
    ``supplier`` and are removed from the CSV. Hydrogens are added (with
    coordinates) to every molecule before writing the SDF. The order of rows
    in the CSV and of molecules in the SDF is the same.

    Parameters
    ----------
    df : pandas.DataFrame
        Final table of selected molecules. Modified in place (internal
        columns are dropped).
    supplier : sequence of rdkit.Chem.Mol
        Molecules indexable by the ``"Supplier order"`` values (or by
        ``"Concatenated Supplier order"`` for pooled output).
    csv_path, sdf_path : pathlib.Path
        Output file paths.
    log : RunLogger
        Logger used to record the written files.
    """
    if 'Concatenated Supplier order' in df.columns:
        selected_mols = [supplier[i] for i in df['Concatenated Supplier order'] if supplier[i] is not None]
        df.drop('Concatenated Supplier order', axis=1, inplace=True)
    else:
        selected_mols = [supplier[i] for i in df['Supplier order'] if supplier[i] is not None]
    df.drop('Supplier order', axis=1, inplace=True)

    with Chem.SDWriter(sdf_path) as writer:
        for mol in selected_mols:
            mol = Chem.rdmolops.AddHs(mol, addCoords=True)
            writer.write(mol)

    df.to_csv(csv_path, index=False)

    # update log
    log.add(f"  CSV:  {csv_path} ({len(df)} molecules)")
    log.add(f"  SDF:  {sdf_path} ({len(selected_mols)} molecules written)")


def save(input_dfs, docked_scores, docked_molecules,
         suppliers, output_suffix, grouped,
         log, run_counter=""):
    """
    Write the final CSV/SDF outputs.

    Output naming:

    * grouped, single input : ``filterfiesta_<suffix><counter>.{csv,sdf}``
    * grouped, several inputs: ``filterfiesta_grouped_<suffix><counter>.{csv,sdf}``
    * not grouped (``--split``): one pair per input,
      ``filterfiesta_<input stem>_<suffix><counter>.{csv,sdf}``

    Parameters
    ----------
    input_dfs : list of pandas.DataFrame
        Final tables (a single table when ``grouped``).
    docked_scores, docked_molecules : list of str
        Input score/SDF paths, used to name the per-input outputs.
    suppliers : list of rdkit.Chem.SDMolSupplier
        Suppliers of the docked poses.
    output_suffix : str
        Value of ``--output_suffix``.
    grouped : bool
        Whether the results come from pooled inputs.
    log : RunLogger
        Logger used to record the written files.
    run_counter : str, optional
        Suffix returned by `_get_run_counter`.

    Notes
    -----
    In grouped mode only ``input_dfs[0]`` is written, which is correct when
    the tables were pooled by `cluster_filter`. With ``--save_all`` and
    several input files the tables are *not* pooled before this step, so
    only the first input would be written; use a single input file with
    ``--save_all``, or run it once per input.
    """
    log._header("OUTPUT")
    start_time = time.time()
    print("Writing output files...")

    if grouped:
        new_supplier = []
        for sup in suppliers:
            new_supplier += list(sup)
        if len(suppliers) == 1:
            csv_path = Path(f"filterfiesta_{output_suffix}{run_counter}.csv")
            sdf_path = Path(f"filterfiesta_{output_suffix}{run_counter}.sdf")
        else:
            csv_path = Path(f"filterfiesta_grouped_{output_suffix}{run_counter}.csv")
            sdf_path = Path(f"filterfiesta_grouped_{output_suffix}{run_counter}.sdf")
        _write_output(input_dfs[0], new_supplier, csv_path, sdf_path, log)

    else:
        for df, input_csv, input_sdf, supplier in zip(input_dfs, docked_scores, docked_molecules, suppliers):
            input_csv_path = Path(input_csv)
            input_sdf_path = Path(input_sdf)
            csv_path = Path(f"filterfiesta_{input_csv_path.stem}_{output_suffix}{run_counter}{input_csv_path.suffix}")
            sdf_path = Path(f"filterfiesta_{input_sdf_path.stem}_{output_suffix}{run_counter}{input_sdf_path.suffix}")
            _write_output(df, supplier, csv_path, sdf_path, log)

    print("--- Done. %s seconds ---\n\n" % int(time.time() - start_time))
    log.add(f"Completed in {int(time.time() - start_time)} seconds")


def main():
    """
    Command-line entry point: run the full FilterFiesta pipeline.

    Pipeline: molecule matching -> RMSD filter -> docking-score filter ->
    PLIF filter -> clustering -> output. With ``--save_all`` the filters are
    only evaluated (not applied), clustering is skipped, and a table with all
    computed properties is written for every molecule.

    Any exception is written to the log file before being re-raised, and the
    log is closed so that the run time and error are always recorded.
    """
    print("""    ______ ____ __   ______ ______ ____   ______ ____ ______ _____ ______ ___
   / ____//  _// /  /_  __// ____// __ \\ / ____//  _// ____// ___//_  __//   |
  / /_    / / / /    / /  / __/  / /_/ // /_    / / / __/   \\__ \\  / /  / /| |
 / __/  _/ / / /___ / /  / /___ / _, _// __/  _/ / / /___  ___/ / / /  / ___ |
/_/    /___//_____//_/  /_____//_/ |_|/_/    /___//_____/ /____/ /_/  /_/  |_|

""")
    args=create_parser()

    # Avoid overwriting outputs of earlier runs with the same --output_suffix
    run_counter = _get_run_counter(args.output_suffix)
    log = RunLogger(args.output_suffix, run_counter=run_counter)

    if run_counter:
        print(f"Files will be saved with suffix '{args.output_suffix}{run_counter}'")
        log.add(f"Files will be saved with suffix '{args.output_suffix}{run_counter}'")


    log._header("RUN PARAMETERS")
    log.add(f"Run started:         {time.strftime('%Y-%m-%d %H:%M:%S')}")
    log.add(f"Score files:         {args.docked_scores}")
    log.add(f"Molecule files:      {args.docked_molecules}")
    log.add(f"Receptor files:      {args.receptors}")
    log.add(f"Title column:        {args.title_column}")
    log.add(f"Score column:        {args.score_column}")
    log.add(f"SDF title property:  {args.sdf_title_property}")
    log.add(f"Name key:            {args.name_key}")
    if args.sdf_secondary_property:
        log.add(f"SDF secondary property:  {args.sdf_secondary_property}")
    log.add(f"SDF score property:  {args.sdf_score_property}")
    log.add(f"Score cutoff:        {args.score_cutoff}")
    log.add(f"RMSD cutoff:         {args.rmsd_cutoff}")
    log.add(f"PLIF cutoff:         {args.plif_cutoff}")
    log.add(f"Clustering cutoff:   {args.clustering_cutoff}")
    log.add(f"Output size:         {args.output_size}")
    log.add(f"Cluster n workers:   {args.cluster_n_workers}")
    log.add(f"Output suffix:       {args.output_suffix}")
    log.add(f"Grouped mode:        {not args.split}")
    log.add(f"Save all:            {args.save_all}")
    log.add(f"Reference residues:  {args.residues_reference}")

    try:
        # The score property in the SDF defaults to the score column name of the CSV
        if not args.sdf_score_property:
            args.sdf_score_property=args.score_column


        suppliers=[Chem.rdmolfiles.SDMolSupplier(lig) for lig in args.docked_molecules]
        dfs=[pd.read_csv(score,sep=args.separator) for score in args.docked_scores]

        log._header("INPUT FILES")
        for sdf, csv, rec in zip(args.docked_molecules, args.docked_scores, args.receptors):
            mol_count = len(pd.read_csv(csv, sep=args.separator))
            log.add(f"  {sdf}: {mol_count} molecules in score table | receptor: {rec}")

        # STEP 1: match score tables to SDF records
        right_order_dfs, supplier_lengths=match_molecule_order(dfs,
                                            docked_molecules=args.docked_molecules,
                                            receptors=args.receptors,
                                            title_column=args.title_column,
                                            score_column=args.score_column,
                                            sdf_molecule_name=args.sdf_title_property,
                                            sdf_score_property=args.sdf_score_property,
                                            log=log,
                                            secondary_property=args.sdf_secondary_property,
                                            name_key=args.name_key
                                            )

        # STEP 2: pose coherence (RMSD)
        rmsd_filtered_dfs=average_conformer_rmsd(right_order_dfs,
                                                suppliers=suppliers,
                                                docked_molecules=args.docked_molecules,
                                                title_column=args.title_column,
                                                score_column=args.score_column,
                                                rmsd_cutoff=args.rmsd_cutoff,
                                                filter=not args.save_all,
                                                log=log,
                                                secondary_property=args.sdf_secondary_property,
                                                name_key=args.name_key
                                                )

        # STEP 3: docking score
        filtered_docking_dfs=docking_score_filter(rmsd_filtered_dfs,
                                                suppliers=suppliers,
                                                docked_molecules=args.docked_molecules,
                                                score_column=args.score_column,
                                                score_cutoff=args.score_cutoff,
                                                filter=not args.save_all,
                                                log=log
                                                )

        # STEP 4: protein-ligand interaction fingerprint
        plif_filtered_dfs=plif_filter(filtered_docking_dfs,
                                    reference_file=args.residues_reference,
                                    plif_cutoff=args.plif_cutoff,
                                    receptors=args.receptors,
                                    suppliers=suppliers,
                                    docked_molecules=args.docked_molecules,
                                    filter=not args.save_all,
                                    log=log
                                    )

        if args.save_all:
            # Inspection mode: no filtering, no clustering, write all measured properties
            save(input_dfs=plif_filtered_dfs,
            docked_scores=args.docked_scores,
            docked_molecules=args.docked_molecules,
            suppliers=suppliers,
            output_suffix=args.output_suffix,
            grouped=True,
            log=log,
            run_counter=run_counter
            )

        else:
            # STEP 5: clustering and selection of representatives
            clusterd_dfs=cluster_filter(input_dfs=plif_filtered_dfs,
                                    supplier_lengths=supplier_lengths,
                                    suppliers=suppliers,
                                    clustering_cutoff=args.clustering_cutoff,
                                    clusters_to_save=args.output_size,
                                    cluster_n_workers=args.cluster_n_workers,
                                    grouped=not args.split,
                                    log=log
                                    )

            save(input_dfs=clusterd_dfs,
                docked_scores=args.docked_scores,
                docked_molecules=args.docked_molecules,
                suppliers=suppliers,
                output_suffix=args.output_suffix,
                grouped=not args.split,
                log=log,
                run_counter=run_counter
                )
    except Exception as e:
        # Record the failure in the log before propagating it
        log.add(f"\nERROR: {type(e).__name__}: {e}")
        log.close()
        raise


if __name__ == "__main__":
    main()