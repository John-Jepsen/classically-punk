#!/usr/bin/env python3
"""
Fetch Spotify artist metadata (genres, popularity) for track artists.

Requires env vars:
  SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, and SPOTIFY_REFRESH_TOKEN

Outputs:
  data_samples/spotify_artists.csv
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import os
from pathlib import Path

import pandas as pd

from classically_punk.ingest.spotify_auth import EnvTokenStore
from classically_punk.ingest.spotify_client import SpotifyAuthConfig, SpotifyClient


def parse_artist_ids(value: str) -> list[str]:
    if not isinstance(value, str) or not value.strip():
        return []
    try:
        parsed = ast.literal_eval(value)
        if isinstance(parsed, list):
            return [str(v) for v in parsed if v]
    except Exception:
        pass
    # Fallback: split by comma
    return [v.strip() for v in value.split(",") if v.strip()]


async def fetch_artists(client: SpotifyClient, artist_ids: list[str]) -> list[dict]:
    records: list[dict] = []
    # Spotify allows up to 50 IDs per request
    for i in range(0, len(artist_ids), 50):
        batch = artist_ids[i : i + 50]
        data = await client.get("artists", params={"ids": ",".join(batch)})
        for artist in data.get("artists", []):
            if not artist:
                continue
            records.append(
                {
                    "artist_id": artist.get("id"),
                    "name": artist.get("name"),
                    "genres": artist.get("genres", []),
                    "popularity": artist.get("popularity"),
                    "followers": artist.get("followers", {}).get("total"),
                }
            )
    return records


async def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Spotify artist metadata.")
    parser.add_argument("--tracks", type=Path, default=Path("data_samples/spotify_tracks.csv"))
    parser.add_argument("--output", type=Path, default=Path("data_samples/spotify_artists.csv"))
    parser.add_argument(
        "--redirect-uri",
        default=os.getenv("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8888/callback"),
        help="Redirect URI registered in Spotify app settings.",
    )
    args = parser.parse_args()

    if not args.tracks.exists():
        raise SystemExit(f"Tracks file not found: {args.tracks}")

    df = pd.read_csv(args.tracks)
    artist_ids = []
    for value in df.get("artist_ids", []):
        artist_ids.extend(parse_artist_ids(value))

    artist_ids = sorted({a for a in artist_ids if a})
    if not artist_ids:
        raise SystemExit("No artist IDs found in tracks file.")

    auth = SpotifyAuthConfig(
        client_id=os.getenv("SPOTIFY_CLIENT_ID", ""),
        client_secret=os.getenv("SPOTIFY_CLIENT_SECRET", ""),
        redirect_uri=args.redirect_uri,
    )
    client = SpotifyClient(auth_config=auth, token_store=EnvTokenStore())
    records = await fetch_artists(client, artist_ids)
    await client.close()

    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(out, index=False)
    print(f"Saved {len(records)} artists to {out}")


if __name__ == "__main__":
    asyncio.run(main())
