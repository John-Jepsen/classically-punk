#!/usr/bin/env python3
"""
Fetch playlist tracks for a set of Spotify playlists and save to CSV.

Requires env vars:
  SPOTIFY_CLIENT_ID, SPOTIFY_CLIENT_SECRET, and SPOTIFY_REFRESH_TOKEN

Outputs:
  data_samples/spotify_tracks.csv
"""

from __future__ import annotations

import argparse
import asyncio
import os
from pathlib import Path

import pandas as pd

from classically_punk.ingest.spotify_auth import EnvTokenStore
from classically_punk.ingest.spotify_client import SpotifyAuthConfig, SpotifyClient


async def collect_tracks(
    client: SpotifyClient,
    playlists_df: pd.DataFrame,
    max_tracks: int,
    max_playlists: int,
    per_playlist: int,
) -> list[dict]:
    tracks: list[dict] = []
    playlists = playlists_df.head(max_playlists).to_dict(orient="records")

    for pl in playlists:
        pl_id = pl.get("id")
        pl_name = pl.get("name")
        if not pl_id:
            continue

        offset = 0
        while True:
            resp = await client.get(
                f"playlists/{pl_id}/tracks",
                params={"limit": 100, "offset": offset},
            )
            items = resp.get("items", [])
            if not items:
                break

            for idx, item in enumerate(items):
                track = item.get("track")
                if not track:
                    continue
                position = offset + idx
                tracks.append(
                    {
                        "playlist_id": pl_id,
                        "playlist_name": pl_name,
                        "track_id": track.get("id"),
                        "track_name": track.get("name"),
                        "artist_ids": [a.get("id") for a in track.get("artists", [])],
                        "artist_names": [a.get("name") for a in track.get("artists", [])],
                        "preview_url": track.get("preview_url"),
                        "duration_ms": track.get("duration_ms"),
                        "popularity": track.get("popularity"),
                        "position": position,
                    }
                )
                if len(tracks) >= max_tracks or position + 1 >= per_playlist:
                    break

            if len(tracks) >= max_tracks or offset + len(items) >= per_playlist:
                break
            if not resp.get("next"):
                break

            offset += len(items)

        if len(tracks) >= max_tracks:
            break

    return tracks


async def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch tracks for playlists.")
    parser.add_argument("--playlists", type=Path, default=Path("data_samples/spotify_playlists.csv"))
    parser.add_argument("--output", type=Path, default=Path("data_samples/spotify_tracks.csv"))
    parser.add_argument("--max-tracks", type=int, default=5000)
    parser.add_argument("--max-playlists", type=int, default=50)
    parser.add_argument("--per-playlist", type=int, default=150)
    parser.add_argument(
        "--redirect-uri",
        default=os.getenv("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8888/callback"),
        help="Redirect URI registered in Spotify app settings.",
    )
    args = parser.parse_args()

    if not args.playlists.exists():
        raise SystemExit(f"Playlists file not found: {args.playlists}")

    playlists_df = pd.read_csv(args.playlists)
    if playlists_df.empty:
        raise SystemExit("Playlists file is empty.")

    auth = SpotifyAuthConfig(
        client_id=os.getenv("SPOTIFY_CLIENT_ID", ""),
        client_secret=os.getenv("SPOTIFY_CLIENT_SECRET", ""),
        redirect_uri=args.redirect_uri,
    )
    client = SpotifyClient(auth_config=auth, token_store=EnvTokenStore())
    tracks = await collect_tracks(
        client,
        playlists_df=playlists_df,
        max_tracks=args.max_tracks,
        max_playlists=args.max_playlists,
        per_playlist=args.per_playlist,
    )
    await client.close()

    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tracks).to_csv(out, index=False)
    print(f"Saved {len(tracks)} tracks to {out}")


if __name__ == "__main__":
    asyncio.run(main())
