---
title: 'Bilt: A Python framework for acausal modelling and mathematical introspection of scientific and engineering systems'
tags:
  - Python
  - scientific computing
  - equation-oriented modelling
  - acausal modelling
  - systems engineering
  - mathematical verification
# Provisional metadata based on the repository maintainers; confirm authorship,
# author order, affiliations, ORCIDs and corresponding author before submission.
authors:
  - name: James Emberton
    affiliation: 1
  - name: Sam Brockie
    affiliation: 1
affiliations:
  - name: Aviation Impact Accelerator, University of Cambridge, United Kingdom
    index: 1
date: 11 December 2026
bibliography: paper.bib
---

# Summary

Scientific and engineering models describe relationships between physical quantities, but implementations often encode these relationships as a fixed sequence of numerical calculations. This can make it difficult to reuse a model when the known and unknown quantities change or to examine the mathematical properties of the model independently of its execution.

Bilt is an open-source Python framework for causal and acausal modelling. Users define relationships and reusable systems, provide known quantities and request unknown quantities. Bilt uses symbolic representations and structural analysis to determine supported calculations, including coupled linear equations across subsystem boundaries. Physical dimensions and named tensor domains are integrated into the modelling abstractions. Opt-in experimental features extend the same representation to symbolic differentiation and conservation verification.

# Statement of need

Engineering researchers frequently combine component models to investigate design alternatives, infer parameters and propagate uncertainty. A component may need to be evaluated in different directions in different studies. Reimplementing the calculation for each direction increases maintenance effort and creates opportunities for inconsistent scientific assumptions. Similarly, dimensional consistency alone cannot establish that an equation represents the intended physical behaviour.

Bilt targets researchers who develop and compose mathematical models in Python and need to reuse those relationships across different computational questions. Its design is intended to preserve model structure for both execution and analysis, rather than requiring researchers to maintain separate numerical and symbolic representations. Bilt is not intended as a general-purpose differential-algebraic equation simulator or optimisation solver.

<!-- TODO: Add a concrete, documented research workflow illustrating the original
     modelling bottleneck and why existing approaches were insufficient. -->

# State of the field

Modelica and OpenModelica provide mature equation-oriented physical modelling, simulation and model transformations [@fritzson2020openmodelica]. ModelingToolkit.jl likewise uses symbolic-numeric representations and composable graph transformations for equation-based modelling [@ma2021modelingtoolkit]. IDAES provides equation-oriented process modelling and optimisation within Python [@lee2021idaes], including tools for structural and numerical model diagnostics [@idaesdiagnostics].

Bilt shares aspects of these approaches. Its specific design emphasis is the combination of request-specific calculation from supplied and requested quantities, reusable Python-native system interfaces, physical dimensions, and named tensor domains within a common symbolic model representation. In particular, the model does not have to be expressed as a time-domain simulation or an optimisation problem in order to answer a supported algebraic question.

<!-- TODO: Strengthen the build-versus-contribute rationale with concrete
     comparisons against ModelingToolkit, Modelica, IDAES/Pyomo and relevant
     Python symbolic/labelled-array tools. Explain the actual design trade-offs
     and avoid claims of uniqueness that are not substantiated. -->

# Software design

Bilt separates system interfaces, which describe the quantities of interest, from implementations, which supply mathematical relationships and directed transformations. Implementations can compose smaller systems. The same relationship can be used for forward calculation or inverse evaluation when the requested rearrangement is supported.

The framework retains symbolic equation structure and analyses dependencies between quantities. A request defines the known and desired quantities; structural matching and planning determine a supported calculation. Coupled linear blocks can be solved together rather than requiring the modeller to manually assemble a matrix. Retaining equations rather than only numerical callables enables these transformations, at the cost of restricting the operations and equation classes that can be analysed.

Physical dimensions are checked during model construction, with compatible unit conversions handled during evaluation. Named tensor axes permit models to be evaluated across scenarios, samples and other domains without expressing every case as a separate scalar model. Python and JAX backends provide alternative numerical execution paths.

Experimental symbolic differentiation and scalar conservation analysis reuse the model representation. For supported scalar polynomial residuals, conservation analysis can discover dimensionally homogeneous identities through exact rational elimination and return source-equation weights that certify an identity. Independently specified expected balances can also be assessed at operating points. Failure to prove an identity using this bounded procedure is not proof that the identity is false; numerical agreement at sampled points is not a general symbolic proof.

<!-- TODO: Add one conceptual architecture figure showing the common symbolic
     representation feeding request-specific computation and mathematical
     analysis. Describe the actual matching and lowering design, including the
     native implementation, after verifying the publication release.
     Candidate additions only after merge and executable validation:
     coordinate-labelled selection/reduction, resolution-independent rod
     stencil, semantic property matching and differential-law verification.
     Keep preview APIs and limitations explicit. -->

# Research impact statement

The public documentation contains worked examples of coupled mechanical systems, hierarchical gas-turbine models, recuperated thermal feedback and battery-electric aircraft mission uncertainty propagation. These illustrate changes in solve direction, composition of subsystems and evaluation over named scenario and sample axes. Bilt is developed at the Aviation Impact Accelerator at the University of Cambridge.

<!-- TODO: Replace this preliminary evidence with specific, substantiated
     research use. Record the scientific question, workflow, Bilt version,
     reproducible inputs/results, independent users or integrations and any
     relevant publications. Obtain permission before disclosing non-public
     research. Add a reproducible correct/incorrect-model verification example
     and analytical checks; report only measured benchmark results.
     Do not treat worked examples alone as evidence of external adoption. -->

# AI usage disclosure

OpenAI ChatGPT was used to assist with software development and preparation of this initial manuscript draft.

<!-- TODO: Authors must confirm all tools, model versions where known, scope
     of use (code, tests, documentation, manuscript and figures), and actual
     human review and validation procedures before submission. Do not assert
     review or verification that has not occurred. -->

# Acknowledgements

<!-- TODO: Confirm contributors, institutional and financial support, grant
     identifiers and any required funder acknowledgements. -->

# References
