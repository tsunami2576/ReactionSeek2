# ReactionSeek 2.0: Page-Grounded Reaction Extraction from Chemical Literature with Vision-Language Models

ReactionSeek2 is a multimodal workflow for extracting structured reaction data from figures in chemistry literature.

This repository accompanies the ReactionSeek2 manuscript. It archives the core extraction and evaluation code, the prompt text disclosed in the Supporting Information, and the result files cited in the paper.

## Table of Contents

- [Project Overview](#project-overview)
- [Core Components](#core-components)
- [Repository Structure](#repository-structure)
- [Prompt Disclosure](#prompt-disclosure)
- [Web Service](#web-service)
- [License](#license)
- [Contributing](#contributing)
- [Contact](#contact)

## Project Overview

ReactionSeek2 converts reaction figures into normalized, machine-readable records. The workflow covers page-level figure classification, molecule detection, and category-specific extraction.

The extracted data then passes through reaction normalization, validation, and evaluation.

The extraction schemas support substrate scopes, condition and catalyst optimization tables, isolated reactions, and total syntheses.

Post-processing resolves compound labels, expands scope variants, sanitizes SMILES, and removes duplicate reactions.

## Core Components

### Structured Reaction Extraction

- Category-specific schemas for substrate scopes, optimization tables, isolated reactions, and total syntheses
- Label resolution and reaction-variant inference for compound series such as `1a`, `2b`, and `3ab`
- Normalized representations of reactants, products, catalysts, reagents, conditions, yields, and stereochemical information

### Chemical Post-processing

- SMILES sanitization and canonicalization with RDKit
- Stereochemistry collection and normalization
- Reaction validation for completeness, molecular structure validity, yield ranges, and label consistency
- Reaction deduplication and warning collection

## Repository Structure

```text
ReactionSeek2/
├── code/
│   ├── src/
│   │   ├── extraction/          # Extraction schemas and post-processing
│   │   ├── prompts/             # Prompt-related labels used by the code
│   │   └── shared/              # Shared utilities
│   └── eval/
│       └── core/                # Field matching, scoring, and token accounting
├── prompt/
│   └── prompt.txt               # Prompt text disclosed in the Supporting Information
└── results/
    ├── aligned13/               # Partial weighted evaluation on 13 papers
    ├── benchmark/               # Benchmark metadata and results on 10 papers
    └── amino/                   # Corpus-level summaries and distributions
```

## Prompt Disclosure

[`prompt/prompt.txt`](prompt/prompt.txt) records the prompt text reproduced or explicitly summarized in the Supporting Information.

It covers page-level classification, molecule-object detection, shared reaction extraction, and category-specific instructions. The file is provided for manuscript transparency rather than as a complete standalone runtime configuration.

## Web Service

A hosted interface to ReactionSeek2 is available at [http://gpu1.luoszgroup.com:18502/](http://gpu1.luoszgroup.com:18502/).

## License

This project is licensed under the MIT License. See the [`LICENSE`](LICENSE) file for details.



## Contributing

Issues and pull requests are welcome. Please use the GitHub issue tracker to report problems or propose changes.

## Contact

For questions about ReactionSeek2, contact [limz21@mails.tsinghua.edu.cn](mailto:limz21@mails.tsinghua.edu.cn) or open a GitHub issue.
