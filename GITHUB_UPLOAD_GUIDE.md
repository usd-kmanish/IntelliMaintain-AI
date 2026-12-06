# Publishing IntelliMaintain AI to GitHub

## 1. Create the repository
1. Sign in at https://github.com.
2. Select **New repository**.
3. Use repository name `IntelliMaintain-AI`.
4. Add a short description such as: `Databricks-based predictive maintenance and AI copilot for MetroPT-3 sensor data`.
5. Choose **Private** initially if your university/team has not approved public release. You can change visibility after reviewing data and permissions.
6. Select **Add a README file** only if you are creating an empty repository without uploading this project's existing README. If uploading the complete project folder, avoid creating a duplicate README.
7. Create the repository.

## 2. Upload this project
1. Extract `IntelliMaintain_GitHub_Final_GitReady.zip` on your computer.
2. Open the extracted `IntelliMaintain_GitHub_Final` folder.
3. Open your new GitHub repository in the browser.
4. Choose **Add file → Upload files**.
5. Drag the *contents* of `IntelliMaintain_GitHub_Final` into the upload area (README.md, docs, numbered stage folders, requirements.txt and .gitignore). Do not upload the outer folder as a nested directory if you want README.md at the repository root.
6. Enter commit message: `Initial commit - IntelliMaintain AI`.
7. Select **Commit changes**.

## 3. Recommended first publication settings
- Start with a **Private** repository until you have checked university rules, dataset licensing/attribution, and any client or workspace restrictions.
- Keep `.gitignore` in the repository root.
- Do not upload raw sensor datasets, Databricks tokens, API keys, passwords, workspace secrets, private model binaries, or confidential screenshots.
- The source ZIP supplied for preparation did not contain the raw MetroPT-3 data files or saved notebook outputs. The documentation reports results verified in the Databricks workspace; readers will need their own authorized Databricks environment and dataset access to reproduce them.
- Review the repository's dataset citation/licence requirements before making it public.

## 4. Check the repository after upload
Confirm that:
- `README.md` appears on the repository home page.
- The numbered folders `00_environment_validation` through `06_streamlit_app` are present.
- `.gitignore`, `requirements.txt`, and the `docs` folder are present.
- Open one `.py` notebook file and verify that Databricks cell markers such as `# COMMAND ----------` and `# MAGIC` are visible.

## 5. Optional: connect Databricks to GitHub
In Databricks, use **Git folders** to connect the repository:
1. Create or open a Git folder in your workspace.
2. Choose GitHub as the provider and authorize access.
3. Paste the repository URL.
4. Clone the repository.
5. Open a `.py` source-export file in the workspace. If needed, use the workspace import option to import it as a notebook.
6. Commit and push any approved changes through the Git integration.

The exact menu labels may vary by Databricks workspace version and administrator settings.
