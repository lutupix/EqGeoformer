# Anonymous Release Checklist

Use this checklist before uploading the repository for double-blind review.

## Keep

- `EqGeoformer/`
- `fairseq/`
- `fairseq_cli/`
- `shells/`
- `setup.py`
- `setup_cython.py`
- `pyproject.toml`
- `requirement.yaml`
- `train.py`
- `README.md`
- `LICENSE`

## Do Not Upload

- raw datasets or processed dataset tensors;
- model checkpoints such as `*.pt`, `*.pth`, `*.ckpt` or `*.safetensors`;
- `logs/`, `wandb/`, TensorBoard event files or launcher logs;
- manuscript files, cover letters, review notes or local paper PDFs;
- absolute paths, local usernames, institution names, student IDs or e-mail addresses.

## Suggested Checks

Run these commands from the release directory:

```bash
git status --short
git check-ignore -v logs/ wandb/ datasets/ dataset/ checkpoints/model.pt
rg -n "<local-user-name>|<author-name>|<institution-name>|<student-id>|<credential-pattern>|@.*\\.edu" .
find . -name "__pycache__" -o -name "*.pyc" -o -name "*.so"
```

Replace the placeholder search terms with the actual private strings that should be absent from the anonymous repository.
