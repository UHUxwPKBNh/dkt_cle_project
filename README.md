# DKT-CLE: Deep Knowledge Tracing and Cognitive Load Estimation

Implementation for the paper:
> Tong, C. & Ren, C. (2025). Deep knowledge tracing and cognitive load estimation
> for personalized learning path generation using neural network architecture.
> *Scientific Reports*, 15, 24925.

## Project Structure
```
dkt_cle_project/
├── config.py                          # Hyperparameters and configuration
├── main.py                            # Entry point
├── requirements.txt                   # Dependencies
├── data/
│   └── data_loader.py                 # Data loading and preprocessing
├── models/
│   ├── knowledge_tracker.py           # KSRS: BiTransformer + GAT
│   ├── cognitive_load_estimator.py    # CLES: CNN + GRU + Ordinal Regression
│   ├── cross_stream_attention.py      # Cross-stream gated attention
│   └── dual_stream_network.py         # Integrated DKT-CLE model
├── optimization/
│   └── path_optimizer.py              # MCTS-based path optimization
├── training/
│   └── trainer.py                     # Training loop
└── evaluation/
    └── metrics.py                     # AUC, RMSE, path quality, etc.
```

## Setup
```bash
pip install -r requirements.txt
```

## Data Format

Prepare CSV files in `data/` directory:

- `interactions.csv`: student_id, question_id, correct, timestamp, response_time, [cognitive_load_label]
- `behavioral.csv`: student_id, timestamp, feature_1, ..., feature_N
- `physiological.csv`: student_id, timestamp, eeg_theta, eeg_alpha, heart_rate, ...
- `knowledge_graph.csv`: source_concept, target_concept

## Usage
```bash
# Train
python main.py --mode train

# Generate learning path
python main.py --mode generate_path --checkpoint checkpoints/best_model.pt

# With custom config
python main.py --mode train --config my_config.yaml
```

## License

See the original paper for academic usage terms.
