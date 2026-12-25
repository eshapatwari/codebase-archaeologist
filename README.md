# Codebase Archaeologist

Understanding how software evolves, one commit at a time.

Codebase Archaeologist is a software analytics project that investigates
the relationship between code evolution, developer activity, structural
dependencies and software maintainability.

The project aims to identify maintenance hotspots and predict future
bug-fix activity by combining repository mining, static code analysis
and machine learning.

> Status: Under active development

## Motivation

Reading source code explains what a system does today. Understanding
its development history provides additional context about how it
reached its current state.

This project explores whether historical and structural characteristics
of a codebase can help developers make better maintenance decisions.

Some of the questions being investigated include:

- Which files experience the most frequent modifications?
- How does code churn relate to software stability?
- How concentrated is developer knowledge across modules?
- How far can the impact of a code change propagate?
- Can historical development patterns predict future bug-fix activity?

## Current Implementation

### Repository Mining

Extracts commit-level and file-level information from Git repositories
using PyDriller.

- Commit metadata and timestamps
- File additions, modifications, deletions and renames
- Line-level change statistics
- Code churn calculation
- Structured dataset generation and validation
