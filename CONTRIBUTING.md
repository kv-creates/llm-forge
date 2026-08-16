# Contributing to LLM Forge

Thank you for your interest in contributing to LLM Forge! This document provides guidelines for contributing to the project.

## Code of Conduct

By participating in this project, you agree to abide by our Code of Conduct. Please be respectful and inclusive in all interactions.

## How to Contribute

### Reporting Bugs

1. Check if the issue already exists in the [issue tracker](https://github.com/kv-creates/llm-forge/issues)
2. Create a new issue with:
   - Clear title and description
   - Steps to reproduce
   - Expected vs actual behavior
   - Environment details (OS, Python version, GPU)
   - Relevant logs or error messages

### Suggesting Features

1. Open an issue with the "enhancement" label
2. Describe the feature and its use case
3. Explain how it would benefit users

### Pull Requests

1. Fork the repository
2. Create a feature branch from `main`
3. Make your changes
4. Ensure tests pass
5. Run linting and type checking
6. Submit a pull request

## Development Setup

```bash
# Clone your fork
git clone https://github.com/your-username/llm-forge.git
cd llm-forge

# Install development dependencies
pip install -e ".[dev]"

# Install pre-commit hooks
pre-commit install
```

## Code Style

We use the following tools:

- **Ruff** for linting and formatting
- **MyPy** for type checking
- **Pytest** for testing

Run checks locally:

```bash
# Format code
ruff format .

# Lint
ruff check .

# Type check
mypy src/

# Run tests
pytest tests/ -v
```

## Testing

- Write tests for new functionality
- Place unit tests in `tests/unit/`
- Place integration tests in `tests/integration/`
- Use fixtures in `tests/fixtures/`
- Mark slow tests with `@pytest.mark.slow`
- Mark GPU tests with `@pytest.mark.gpu`

Run tests:

```bash
# All tests
pytest tests/

# Unit tests only
pytest tests/unit/

# With coverage
pytest --cov=llm_forge tests/
```

## Documentation

- Update README.md for user-facing changes
- Add docstrings to public APIs
- Update configuration documentation for new options
- Build docs locally: `mkdocs serve`

## Commit Messages

Follow conventional commits:

```
type(scope): description

[optional body]

[optional footer]
```

Types: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore`

Examples:
- `feat(trainer): add gradient accumulation support`
- `fix(data): handle empty sequences in tokenizer`
- `docs(config): update LoRA configuration options`

## Release Process

Releases are automated via GitHub Actions when a version tag is pushed:

```bash
git tag v0.1.0
git push origin v0.1.0
```

## Questions?

Open a [discussion](https://github.com/kv-creates/llm-forge/discussions) or issue for any questions.