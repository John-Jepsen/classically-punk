#!/usr/bin/env python3
"""
Interactive OAuth helper for Spotify.

Usage:
  SPOTIFY_CLIENT_ID=... SPOTIFY_CLIENT_SECRET=... \
  python scripts/spotify_oauth_helper.py --redirect-uri http://127.0.0.1:8080/callback

The script prints an auth URL, then prompts for the returned "code" and
exchanges it for tokens. The refresh token is saved to
data_samples/spotify_tokens.json (gitignored) and printed for env export.
"""

from __future__ import annotations

import argparse
import os

from classically_punk.ingest.spotify_auth import (
    FileTokenStore,
    build_auth_url,
    exchange_code_for_token,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Spotify OAuth refresh token.")
    parser.add_argument(
        "--redirect-uri",
        default="http://127.0.0.1:8080/callback",
        help="Redirect URI registered in Spotify app settings.",
    )
    parser.add_argument(
        "--scope",
        default="user-library-read playlist-read-private",
        help="OAuth scopes (space-separated).",
    )
    parser.add_argument(
        "--show-dialog",
        action="store_true",
        help="Force Spotify to show the authorization dialog.",
    )
    args = parser.parse_args()

    client_id = os.getenv("SPOTIFY_CLIENT_ID")
    client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")
    if not client_id or not client_secret:
        raise SystemExit(
            "Missing SPOTIFY_CLIENT_ID or SPOTIFY_CLIENT_SECRET in environment."
        )

    auth_url = build_auth_url(
        client_id=client_id,
        redirect_uri=args.redirect_uri,
        scope=args.scope,
        show_dialog=args.show_dialog,
    )

    print("\nOpen this URL in a browser and authorize:")
    print(auth_url)
    print("\nAfter approval, you will be redirected to your redirect URI.")
    print("Copy the full redirected URL and paste the 'code' parameter below.\n")

    code = input("Paste the code value here: ").strip()
    if not code:
        raise SystemExit("No code provided.")

    token_data = exchange_code_for_token(
        client_id=client_id,
        client_secret=client_secret,
        code=code,
        redirect_uri=args.redirect_uri,
    )

    store = FileTokenStore()
    store.save(token_data)

    refresh = token_data.get("refresh_token")
    access = token_data.get("access_token")
    print("\nSaved tokens to data_samples/spotify_tokens.json")
    if refresh:
        print(f"Refresh token (export this): {refresh}")
        print("\nExample:\nexport SPOTIFY_REFRESH_TOKEN=\"{}\"".format(refresh))
    if access and not refresh:
        print("Warning: no refresh token returned. Check scopes and app settings.")


if __name__ == "__main__":
    main()
