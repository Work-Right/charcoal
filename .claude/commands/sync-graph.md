# Sync Decision Graph to GitHub Pages

Export the current decision graph to docs/graph-data.json. On a public repo, `.github/workflows/deploy-pages.yml` then publishes `docs/` to GitHub Pages; on a private repo it doesn't, and Pages must stay off (graph-data.json stores verbatim prompts, and a Pages site can be public even when the repo is private).

## Steps

1. Run `deciduous sync` to export the graph
2. Show the user how many nodes/edges were exported
3. If there are changes, stage them: `git add docs/graph-data.json`

On a public repo, run this before any push to main so the live site has the latest decisions.
