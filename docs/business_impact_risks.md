# Business Impact and Risk Assessment

## Business impact

- **Discovery uplift:** Accurate genre classification improves playlisting and search relevance, which increases session length and retention.
- **Catalog operations:** Automated labeling reduces manual tagging effort and speeds up ingestion for new releases.
- **Editorial tooling:** Feature embeddings and maps provide explainable context for curators and marketing teams.
- **A/B experimentation:** Model scores can be used to segment content and measure uplift for recommendations.

## Key assumptions

- Genre labels are internally consistent for the training set.
- Preview clips (or external datasets) are representative of full tracks.
- Audio features extracted at fixed sample rate and duration capture genre cues.
- Class balance is adequate after cleaning and filtering.

## Risks and mitigations

- **Label noise and bias:** Genres are subjective and may encode cultural bias. Mitigate with multi-source labels and inter-annotator checks.
- **Licensing and compliance:** Preview use may be restricted. Ensure data sources are licensed and track provenance in `docs/`.
- **Cold start coverage:** New or rare genres can be under-represented. Mitigate with class weighting and active sampling.
- **Misclassification impact:** Wrong labels can harm user trust and creator visibility. Add confidence thresholds and human review paths.
- **Model drift:** Catalog and genre trends evolve. Monitor performance and retrain on a cadence.
- **Privacy and security:** Avoid storing personally identifiable user signals in training data; use aggregated metrics.

## Decision policy

- Use the linear regression baseline as a sanity check only.
- Promote models based on validated accuracy, stability across classes, and auditability.
- Keep a manual override workflow for edge cases and sensitive content.
