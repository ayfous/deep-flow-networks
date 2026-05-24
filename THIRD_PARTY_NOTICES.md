# Third-Party Notices

The MIT license in this repository applies to the DFN code written for this project.

## LEMON

DFN forward passes use the LEMON graph optimization library. LEMON is distributed under the Boost Software License 1.0. This repository does not vendor LEMON; install it through the provided conda environment or another package manager.

## Gurobi

The ICML optimization experiments require Gurobi and a valid Gurobi license. Gurobi is proprietary software and is not distributed with this repository.

## MDVSP Data

The main-text MDVSP experiment uses the public benchmark instance `RN-16-3000-05.dat`, cited in the ICML submission as:

Sarang Kulkarni, Mohan Krishnamoorthy, Abhiram Ranade, Andreas T. Ernst, and Rahul Patil. A benchmark dataset for the multiple depot vehicle scheduling problem. Data in Brief, 2019.

Article DOI: https://doi.org/10.1016/j.dib.2018.12.055

The article is distributed under CC BY-NC-ND 4.0. The data is third-party material and is not covered by this repository's MIT license.
