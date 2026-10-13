# Processed Dataset

Datasets we build ourselves: scraped web pages, text extracted from PDFs, collected or merged CSVs, cleaned
versions of the competition data, features and embeddings.

## Convention

One folder per dataset version: `<name>_v<N>/`. Never overwrite a version; make `_v<N+1>` instead.

```
Processed Dataset/
└── <name>_v<N>/
    ├── README.md     source(s), date collected, script that built it, row count, columns, licence / usage notes
    ├── raw/          what was downloaded or scraped, untouched (PDFs, HTML, CSVs)
    ├── build.py      the script that turns raw/ into the final files (or a path to it in Scripts/)
    └── <files>       the final dataset (CSV / Parquet / JSONL)
```

## Before training on anything here

Check the competition rules on external data (`CLAUDE.md` §1a) and record the decision in the dataset's README.

## Git

Data files (CSV, PDFs, large binaries) are gitignored; the READMEs and build scripts are committed, so anyone can
rebuild a dataset.
