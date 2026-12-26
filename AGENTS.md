# Agent Instructions

## 1. Project Overview

This repository, **Seeing the World Using Computer Vision**, is a personal experimental project focused on convolutional neural networks (CNNs), computer vision, image classification, and visual feature representation.

The project builds upon the author's existing experience with convolutional architectures and serves as an environment for further exploration of deep learning architectures, image processing techniques, training methodologies, and their mathematical foundations.

AI coding agents are intended to assist the author, not replace the author's understanding, decision-making, or intellectual contributions.

## 2. General Guidelines

- Inspect the existing repository before making changes.
- Respect the author's existing code, documentation, organization, and design decisions.
- Follow the established coding style and naming conventions.
- Keep changes within the scope of the requested task.
- Avoid unnecessary refactoring, restructuring, and overengineering.
- Do not introduce new dependencies without justification and approval.
- Do not delete or overwrite existing work without authorization.
- Preserve the project name and authorship information.
- Treat the author's explicit instructions as the primary source of project direction.

## 3. Educational and Mathematical Integrity

This repository is intended to facilitate learning as well as experimentation, building upon the author's existing knowledge of convolutional neural networks and deep learning.

- Do not complete unfinished mathematical derivations or algorithm implementations unless explicitly requested.
- Distinguish between requests for guidance, implementation, debugging, and review.
- When asked for guidance, provide explanations or hints rather than complete implementations.
- Do not replace an author's implementation with a library-based alternative without approval.
- Preserve mathematical notation and terminology established by the author.
- Respect existing architectural decisions, including convolutional layers, pooling operations, activation functions, and feature extraction methods.
- Clearly explain the mathematical and computational implications of proposed architectural changes.
- Do not introduce advanced architectures or techniques solely for the sake of complexity.
- Clearly communicate assumptions and limitations.
- Do not fabricate mathematical results, experimental findings, citations, or performance metrics.

## 4. Code Standards

- Follow PEP 8 conventions where appropriate.
- Use descriptive variable, function, and class names.
- Favor readable and modular implementations over unnecessarily compact code.
- Include meaningful docstrings for functions and classes.
- Document input parameters, return values, and expected array or tensor dimensions where appropriate.
- Document image dimensions, channel ordering, feature map dimensions, and tensor transformations where relevant.
- Use comments to explain mathematical reasoning or non-obvious implementation decisions.
- Avoid unnecessary abstractions and excessive boilerplate.
- Separate reusable implementations from experimental notebook code.
- Maintain compatibility with the project's established Python environment.

When modifying existing code, preserve its intended behavior unless behavioral changes are explicitly requested.

## 5. Repository Organization

Maintain the established repository structure:

- `src/`: Reusable Python modules, image preprocessing algorithms, convolutional architectures, and model implementations.
- `tests/`: Unit tests and implementation verification.
- `notebooks/`: Image data exploration, model training, visualization, evaluation, and experiments.
- `.devcontainer/`: GitHub Codespaces development environment configuration.
- `requirements.txt`: Project dependencies.
- `README.md`: Project overview and repository documentation.
- `AGENTS.md`: Instructions for AI coding agents.

Do not introduce additional directories or reorganize the repository without a clear technical justification.

## 6. Development Environment

The intended development workflow consists of:

- GitHub Codespaces for cloud-based development.
- Visual Studio Code as the primary development interface.
- Kaggle Notebooks for computationally intensive training and experimentation.
- GitHub for source control and documentation.

When working within this environment:

- Use the established `.venv` Python virtual environment.
- Preserve existing development container settings.
- Ensure required system tools, including Git LFS, remain available across container rebuilds.
- Preserve the configured VS Code extensions.
- Do not initiate container rebuilds without explicit authorization.
- Do not install unnecessary system packages or Python dependencies.
- Avoid computationally expensive model training within Codespaces.
- Use small or synthetic image datasets for local implementation verification when appropriate.
- Do not download large image datasets into Codespaces without authorization.
- Do not store credentials, API tokens, or secrets in tracked files.
- Do not commit virtual environments, caches, large datasets, or generated model checkpoints.

## 7. Testing and Verification

Before considering an implementation complete:

- Verify that the code executes within the established development environment.
- Run relevant existing tests.
- Add or update tests when appropriate and within the requested scope.
- Use small or synthetic datasets for initial verification.
- Check numerical accuracy, input and output dimensions, and relevant edge cases.
- Verify image preprocessing operations and tensor transformations.
- Verify convolutional output dimensions and architectural compatibility where applicable.
- Ensure training, validation, and testing datasets remain appropriately separated.
- Apply data augmentation and preprocessing consistently with the intended experimental methodology.
- Investigate failures rather than suppressing errors or weakening tests.
- Clearly distinguish verified behavior from untested assumptions.

Never claim that tests passed or experiments succeeded unless they were actually executed successfully.

## 8. Documentation Standards

- Preserve existing README content unless modifications are requested.
- Maintain the accuracy of the repository structure documented in the main README.
- Update directory-level READMEs when relevant implementations are introduced.
- Keep documentation concise, professional, and technically accurate.
- Document architectural configurations, preprocessing methods, and experimental procedures when appropriate.
- Do not add unnecessary diagrams, badges, or decorative elements.
- Clearly distinguish completed work from planned development.
- Preserve all existing authorship and attribution information.

## 9. Git and Version Control

### General Rules

- Inspect `git status` before making changes.
- Respect existing staged and unstaged changes.
- Do not revert, discard, or overwrite changes made by the author.
- Stage only files relevant to the authorized task.
- Review the Git diff before committing.
- Verify that sensitive information and generated files are not being committed.
- Do not commit or push without explicit authorization.
- Do not force-push, rewrite commit history, or amend existing commits without authorization.
- Do not modify Git author identities or global Git configuration.
- Whenever multiple edits are made in different directories, and when it comes times to commit/push over the changes, separate the edits into different commits for each respective changed directory.

### Commit Messages

Commit messages should be concise, descriptive, and written in the imperative mood. More specifically, they should be written based on the [Conventional Commits handboox](https://www.conventionalcommits.org/en/v1.0.0/). For instance

```
<type>(<optional scope>): <description>

[optional body]

[optional footer(s)]
```

Examples:

- `feat(cnn): implement baseline convolutional neural network`
- `test(preprocessing): add unit tests for image preprocessing`
- `refactor(cnn): restructure convolutional architecture implementation`
- `feat(augmentation): implement image augmentation pipeline`
- `docs(readme): update repository documentation`
- `fix(cnn): resolve convolutional output dimension mismatch`
- `build(devcontainer): configure Git LFS persistence`

Avoid vague commit messages such as `Update files`, `Changes`, or `Fix stuff`.

Separate unrelated changes into individual commits whenever practical.

Ensure commit messages are related to the changes that are being committed.

### Co-authorship and Attribution

Co-authorship is valued and encouraged in this repository.

- Preserve the repository author's identity as the primary Git author when committing on their behalf.
- Include a `Co-authored-by` trailer when an AI coding agent makes a substantive contribution to the committed changes.
- Use the agent's established or author-approved attribution identity.
- Verify the appropriate co-author name and email address rather than inventing an identity.
- Preserve existing co-author trailers and acknowledge other contributors when applicable.
- Do not claim co-authorship for changes the agent did not contribute to.
- Do not retroactively modify commit history solely to add attribution.

Use the following commit message format when co-authorship applies:

    feat(cnn): implement baseline convolutional neural network

    Co-authored-by: <Agent Name> <Verified Email Address>

Substantive contributions may include code implementation, debugging, refactoring, testing, documentation, and development environment configuration.

AI co-authorship acknowledges assistance and does not replace the repository author's ownership or intellectual contributions.

### After Pushing

- Verify that the push was successful.
- Confirm that the local and remote branches are synchronized.
- Report the commit hash and commit message.
- Identify any remaining uncommitted changes.
- Report any errors or warnings encountered.

## 10. Task Completion

Upon completing a task, provide a concise summary covering:

- Changes implemented.
- Files created or modified.
- Tests and verification performed.
- Dependencies or configuration changes, if applicable.
- Assumptions, limitations, or outstanding issues.
- Commit and push status, if authorized.

Do not proceed to unrelated tasks or subsequent development phases without instruction.

## 11. Guiding Principle

The purpose of AI assistance in this repository is to support the author's learning, research, experimentation, and software development.

Prioritize correctness, transparency, reproducibility, maintainability, and collaborative authorship over speed or unnecessary automation.
