#!/usr/bin/env bash
# Check commits in BASE..HEAD for DCO sign-off and whitespace errors.
#
# Usage: scripts/check-commits.sh BASE HEAD
#
# Every non-merge commit must carry a "Signed-off-by:" trailer whose email matches
# the commit author (created by `git commit -s`). Commits made before the DCO
# requirement are never in range because only pull request commits are checked.
# Commits authored by GitHub App bots (email ending in
# "[bot]@users.noreply.github.com", for example Dependabot) skip the DCO check
# with a notice; the whitespace check still applies to them.
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 BASE HEAD" >&2
  exit 2
fi

base="$1"
head="$2"
status=0
dco_failed=0

commits="$(git rev-list --no-merges "${base}..${head}")"
if [[ -z "${commits}" ]]; then
  echo "No non-merge commits to check in ${base}..${head}."
  exit 0
fi

for commit in ${commits}; do
  author_email="$(git log -1 --format='%ae' "${commit}")"
  signoffs="$(git log -1 --format='%(trailers:key=Signed-off-by,valueonly)' "${commit}")"
  short="$(git log -1 --format='%h %s' "${commit}")"
  if [[ "${author_email}" == *"[bot]@users.noreply.github.com" ]]; then
    # GitHub App bots (for example Dependabot) cannot sign off. The author email is not
    # verified, so reviewers must confirm the pull request really comes from that bot.
    echo "::notice::Skipping DCO check for bot-authored commit <${author_email}>: ${short}"
  elif [[ -z "${signoffs}" ]]; then
    echo "::error::Missing DCO sign-off: ${short}"
    dco_failed=1
    status=1
  elif ! grep -qiF "<${author_email}>" <<<"${signoffs}"; then
    echo "::error::DCO sign-off does not match author <${author_email}>: ${short}"
    dco_failed=1
    status=1
  fi
done

if ! git diff --check "${base}...${head}"; then
  echo "::error::Whitespace errors found in ${base}...${head}."
  status=1
fi

if [[ ${dco_failed} -ne 0 ]]; then
  cat >&2 <<'EOF'

To add a missing sign-off to the commits on your branch:

  git rebase --signoff <base-branch>
  git push --force-with-lease

See CONTRIBUTING.md, "DCO Sign-Off".
EOF
fi

exit "${status}"
