import { FIXTURE_FILES } from "./config.js";

const FIXTURE_BASE = "/static/fixtures";

async function loadOne(name) {
  const response = await fetch(`${FIXTURE_BASE}/${name}.json`, {
    headers: { Accept: "application/json" },
  });
  if (!response.ok) {
    throw new Error(`Fixture ${name}.json is missing (HTTP ${response.status}).`);
  }
  return response.json();
}

export async function loadFixtures() {
  const entries = await Promise.all(
    FIXTURE_FILES.map(async (name) => [name, await loadOne(name)]),
  );
  return Object.fromEntries(entries);
}

export function fixtureUrl(name) {
  return `${FIXTURE_BASE}/${name}.json`;
}
