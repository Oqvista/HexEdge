# HexEdge Coach

A live TFT coach in your browser. While you play, it reads your game from the screen (your board, shop, gold, the lobby's boards as you scout them) and tells you what to do next round: the comp to go for from your spot, which units to look for, when to level and roll, items, augments, and who's contesting you. It knows Double Up too, and shows your teammate's needs next to yours.

## What you need

- Windows 10 or 11
- An NVIDIA graphics card (RTX) with a recent driver (version 580 or newer)
- TFT in 16:9: 2560x1440 or 3840x2160 (4K)
- About 10 GB of free disk space for the app; the first start downloads several GB

## Install (once)

1. On this page click the green **Code** button → **Download ZIP**.
2. Unzip it somewhere you'll keep it, e.g. `Documents\HexEdge`.
3. Double-click **HexEdge-Coach.bat** in that folder.
   - If Windows says *"Windows protected your PC"*: click **More info** → **Run anyway**.
   - The first start installs everything it needs (Git and Python 3.12 if they're missing, then the app's parts, several GB). That takes a while, and Windows may ask for permission once: click **Yes**.

## Every time

1. Double-click **HexEdge-Coach.bat**. It checks for a newer version (and downloads it), installs anything new, and opens the coach in your browser (`http://127.0.0.1:8766`).
2. In TFT, press **F9** when a game starts. That starts recording; the coach fills in as you play. It stops by itself when the game closes (or press F9 again).
3. Scout with the in-game key for the next board (**3**): every board you look at is read.
4. Keep the black window open while you play; closing it stops the app. If you close it mid-game, that game is finished reading the next time you start the app.

After a game the app finishes reading it in the background (a few minutes) and then deletes the video, so only the results stay (a few MB per game).

## Settings

`recorder\config.toml` and `coach\config.toml` (made on the first start). Updates never touch them or your games (`recorder\data\sessions`).

- Other in-game keys: `[keys]` in `recorder\config.toml`: `next_board` (the key you scout with), `own_board`, `start_stop` (F9).
- Keep videos: `keep_video = true` under `[storage]` (about 3.6 GB per game).

## If something goes wrong

- **Something doesn't work:** double-click **HexEdge-Diagnostics.bat**. It packs the app's logs, settings and what it read in your last 3 games (no video, no screenshots; the player names of those lobbies are in it) into a zip on your desktop. Send that zip to whoever helps you.
- **The window shows a red or yellow message:** it says what failed. Most often it's the internet connection: start again.
- **The coach stays empty during a game:** did you press F9? The header shows whether it's recording.
- **Start from scratch:** delete the folders `recorder\.venv` and `recorder\.venv-paddle` and start again; they're set up anew.
- Logs: `recorder\data\logs`.
