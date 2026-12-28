# Musiclyse

![Musiclyse - Local Music Discussion](https://gourlish.altervista.org/musiclyse/musiclyselogo.svg)

<p align="center">
  <img src="https://gourlish.altervista.org/musiclyse/mascot.png" width="298.5" alt="Description of image">
</p>

![Your Musicology Mate](https://gourlish.altervista.org/musiclyse/slogannew.svg)

![Chat About Your Songs](https://gourlish.altervista.org/musiclyse/chat.svg)

![100 Percent Local](https://gourlish.altervista.org/musiclyse/local.svg)

# About:

Musiclyse is a Python script designed for high-spec Macs (it is easily portable to good quality Linux PCs) that enables local conversations about music. It utilises a multi-step song processing pipeline linked to an Ollama hosted local LLM of the user's choice. This consists of a pipeline process of Gemma 4 (in 0.7 and later), MOSS-Music, Essentia/PANNs, Discogs-400 genre detection to aid PANNs, Demucs separation fed to Jamendo, Tsumugi+SheetSage2 for melody transcription (in 0.9.3 and later), Wikipedia database RAG retrieval for artist context, metadata analysis (which will improve recognition for lyrics), several other smaller models, and a whole load of algorithmic code to glue these together so they work optimally. You're welcome to help improve the project to make its song recognition better!

# Key features:

The following features are all included in Musiclyse 0.9.2, alongside others:

* Beat, melody, genre, vocal, song key, song structure, scale and era analysis. Accuracy for many things has been significantly improved in 0.7.
* Talk about the music theory behind a song.
* Can get accurate facts about music adjacent topics via an optional Wikipedia-based database add-on file.
* Will talk about the concept of the songs or compare and contrast two or more different songs. You can ask it anything you can ask a normal chatbot, and it will be able to bring songs into context with the chat.
* Supports image analysis (if used with an image-supporting model), including animated GIFs.
* LLMs can be swapped out easily in the script. Currently it is optimised for use with Gemma 4 31B; for less powerful systems Gemma 4 26B is recommended.
* Save your analysed song data to JSON files, then load them quickly in a new session.
* Run an overnight batch of songs to JSON files that can be fast loaded at a later time.
* Create your own personas and hear their opinions about songs, as well as testing their knowledge.
* Import two tracks together to compare them easily via both musical and sonic signature analysis.
* Specify a range (x seconds to y seconds) in a track to analyse for faster processing and more precise analysis.
* Export your .json files to specially formatted .txt files, allowing any general purpose LLM to "listen" to music and have highly contextual discussions about one or more songs. You can do this via musiclyse_export.py.
* Analyse general audio, for example interviews, via a much faster pipeline
* Seamlessly analyse and discuss music videos, silent videos, general audio videos, and hybrid videos containing both audio and music
* Save memories for a highly personalised music obsessed friend, plus memories for each custom persona

## The Musiclyse Pipeline

Below is the pipeline for Musiclyse 0.9.2:

![](https://gourlish.altervista.org/musiclyse/pipelineimg09-2/pipeline1.png)

![](https://gourlish.altervista.org/musiclyse/pipelineimg09-2/pipeline2.png)

![](https://gourlish.altervista.org/musiclyse/pipelineimg09-2/pipeline3.png)

![](https://gourlish.altervista.org/musiclyse/pipelineimg09-2/pipeline4.png)

![](https://gourlish.altervista.org/musiclyse/pipelineimg09-2/pipeline5.png)

![](https://gourlish.altervista.org/musiclyse/pipelineimg09-2/pipeline6.png)

![](https://gourlish.altervista.org/musiclyse/pipelineimg09-2/pipeline7.png)

![](https://gourlish.altervista.org/musiclyse/pipelineimg09-2/pipeline8.png)

![](https://gourlish.altervista.org/musiclyse/pipelineimg09-2/pipeline9.png)

![](https://gourlish.altervista.org/musiclyse/pipelineimg09-2/pipeline10.png)

## Version history:

* Currently in development - Musiclyse 0.9.3 - This update will replace Omnizart's rather inaccurate MIDI transcriptions with a rule-finetuned Tsumugi+SheetSage2 based algorithm that delivers significantly more accurate MIDI. I have a working development build with the new MIDI algorithm integrated into the pipeline, and can say that this update will significantly improve Musiclyse's understanding of songs.
* 2026/12/24 - Musiclyse 0.9.2 - Introduced hybrid videos - audio videos that contain song portions - This is great for analysing footage such as a concert video, or simply a vlog with a musical portion where you want more detail on how the music sounds, and they support multiple music segments. To use, run /hybridvideoanalyse "pathto/video" --music X:XX-Y:YY; load them the same way as you would for any other type of video with /hybridvideoload; hybrid videos have the same functionality otherwise as other types of videos (/hybridvideobatch is unavailable though since each hybrid video requires user input for song timings). You can now give artist and song metadata to music videos and song portions of hybrid videos via --artist "" --title "". Musiclyse can now understand animated GIFs (in the default persona and with custom personas, but not in games) - copy the path of a GIF into a conversation and it can chat about it, or you can alternatively use /silentvideoanalyse or /silentvideobatch to analyse them with a custom configuration (animated WebP, PNG or AVIF images are not currently supported). You can use --gif-fps to set the speed of an animated GIF, and --check-fps to show the frame rate of a GIF or video without anything being sent to the conversation. The song portions of music videos (and hybrid videos) now export to --level plus .txt files automatically - if you want to change this to a different level, change MUSICVIDEO_EXPORT_LEVEL in the user settings file. Musiclyse will now import a small amount of artist or actor knowledge (artist/actor cards) from the Wikipedia RAG database into conversations the first time you mention them in a conversation with the default persona, with minimal token overhead, to reduce Gemma's chance of hallucinating facts about them; this does not currently apply to custom personas or game personas (note: this has only been tested on the newer December databases, not on the August ones). You can now write multi paragraph messages - to move to a new line, use shift+return; you can return to the previous line by holding down the left key beyond the left of your current line, or on longer messages, up/down to move to the previous line (pressing up beyond the top of a long user prompt will return to the previous prompt); commands will only work on the first paragraph of a multi paragraph user prompt, although images will work in later ones (messages can be truncated if too long, in which case you will now be told). /quiet now works across different media types consistently. /audiovideoload will now name videos left out because the video and sound couldn't be confirmed as from the same original file. Resolved an issue with videos where briefly seen people were being counted as main people in videos; they are still seen but now flagged as only briefly seen, and are no longer guaranteed a still sent to the chat. Further improved chat agreeability problems that still existed in 0.9.1 for both the default persona and custom personas. Custom personas with character images have the image kept in the context when a conversation reaches a length where it is trimmed. Saved memories can now take up to 4000 conversation tokens instead of 2000 (4000 requires your context limit to be set to at least 100000). Reduced a problem where saved memories influenced who Gemma thought people were. Headings in /deeptalk conversations are now plainer and have fewer corny AI tropes (this change is targeted at the default persona). Musiclyse will now say, on startup, if the Wikipedia database has been detected, and the name of the file. Fixed some inconsistencies and inaccuracy issues with song export files (the song analysis pipeline remains unchanged from 0.9.1). Loaded exports can now, by default, fill up to 85% of a chat's context space, up from 75%. The installer will now detect versions of macOS older than 14 (Sonoma). Makes a number of general bug fixes, including other inconsistencies, the addition of new error messages for unsupported behaviour, and fixes relating to context reload issues. **NOTE: I would also advise anyone running Musiclyse 0.9.2 and later not to change the chatbot from Gemma 4, since there is a lot of prompting to resolve edge case behaviour that has only been tested with Gemma 4 and may perform differently with other models.**
* 2026/12/14 - December 2026 Wikipedia Database updates - updated music_wiki_lite.db and music_wiki_heavy.db to Wikimedia's 1st December 2026 dump. The heavy database also now includes additional pop culture articles that were not in the August revision, and also contains fixes preventing image captions from being included in articles. By default Musiclyse is configured to use music_wiki_heavy.db, which should be in your root installation folder (the one you launch the software from). If you're on a tighter storage budget and want to use music_wiki_lite.db, change the WIKI_DB_PATH flag in musiclyse-(version)-settings.py to  WIKI_DB_PATH = "music_wiki_lite.db".
* 2026/12/14 - Musiclyse 0.9.1 - Fixed an issue where both the default and custom chat personas became too agreeable if the user gave an opinion that didn't match the evidence - they are now less swayed by the user when it comes to giving their own opinion. Fixed an issue where custom personas could randomly switch mid-conversation to a secondary character that was mentioned in a prompt. Overhauled how image based personas work and the safety check criteria for image based personas. Strengthened the safety check for text based persona prompts. Improved detection of separate individuals in videos, and attempted improvement of what each individual in a video looks like. Doubled the default token limit in conversations for video analysis files from 32000 to 64000. Beat grids for songs can now show a different time signature where a song is not in 4/4. Implemented a warning on /songanalysis and /songbatch for songs without any tagged lyrics. Implemented a warning (which only occurs the first time in a session) for the /undo command, stating that it will delete content in the terminal window that predates the start of the current Musiclyse session. Fixes various issues that had affected certain song export files, including Auto-Tune being falsely stated for tracks released before 1997, general pitch correction on tracks predating 1978, songs on compilation albums being states as from the year of the compilation album, unusually high note false positives, and cases where modes were incorrectly detected. Added the /about command, and updated the design of the logo screen that you'll see on startup and if you type /about.
* 2026/12/05 - Musiclyse 0.9 - Tidied the /help menu. Subsequent (after the first) loaded export files in chats now reuse the same notes as the initial song export, allowing noticeably lower token usage with the same accuracy. Changes many commands to improve clarity, consistency and reliability - see the full list down below. Can now analyse general purpose audio such as interviews via a much simpler pipeline, including non-music audio videos (via /audiovideoanalyse and /audiovideoload). You can now load multiple videos on one line. Improved video analysis handling - it will now focus on importing images of frames that contain different subjects in a video. Video analysis handling has also been improved, reducing slowdowns from errors. The /songexport and /audioexport commands now only write songs without a specified export; use the new --all flag to overwrite all existing files if copies already exist. You can now manually specify the language of a song or piece of spoken audio via --language when using the single-analysis mode (this is not available in batch mode). You can now save and load personas via /personasave and /personaload. Saved personas can have their own memories. The commands /memory status and /memory check have been introduced to allow you respectively to check if a current persona has its memories on or off, along with being able to check the current memory status of all personas. Apostrophes in names and questions should no longer break commands. Musiclyse can now write essays via /deeptalk - this will work in all personas except game ones. You can now specify the number of stills to import with videos up to a maximum of 256 (it still defaults to 6). Refined the Wikipedia /lookup and /lookup-search retrieval algorithm for finding the most relevant bits of articles to keep token use down; also implemented /lookup-full and /lookup-full-search for importing entire Wikipedia articles into the chat context window. The commands /songload and /audioload will now work after a query rather than only before it, consistent with other commands. Improved token optimisation for importing images (this will cause Musiclyse to hang for a few seconds to a minute, depending on your machine, while it checks your version of Ollama the first time you start it up, or after an Ollama update). Implemented the commands /songfind, /similar and /library for better analysed song overview purposes, and /play to allow you to hear sections of your songs in conversations. Implements across the board bug fixes. Ollama's background window will now, by default, close with Musiclyse. I've also bundled 0.9 with an Ollama behaviour override settings file. Makes some improvements and fixes to song exports. The song analysis pipeline remains more or less unchanged from 0.8 with the exception of a handful of fixes. The vast majority of tracks will analyse identically to in 0.8, and your 0.8 .json files are still compatible with 0.9 (you should re-export them).
* 2026/11/20 - Musiclyse 0.8 - Split the script from a monolithic piece into smaller modules for better reliability. Settings are in their own file. Whisper now detects the language of a song before transcribing lyrics to avoid hallucinations (eg: English being incorrectly transcribed into Welsh gibberish). Improvements in MIDI detection for more accurate music theory discussion on tracks. Timestamp and section labelling rules have been retuned to account for the changes in MIDI detection. Improvements made to how the singer identity stage looks up an artist and song via the Wikipedia RAG database, as well as other singer identity accuracy improvements. The default chatbot now knows the current date (its own knowledge is still limited to Gemma 4's cutoff of circa January 2025), and knows it is running locally rather than in the cloud. This does not apply to custom or game personas. Added /undo command, allowing you to delete the previous question/response and any content shared with it (videos/images/songs/wiki database articles). Improved Wikipedia /lookup capabilities and refined the /lookup-search tool. Implemented some hallucination mitigations for the default persona chat. Removed context limit of 8 images per request; you can now fit in as many as will fit within the context window. Implemented some formatting tweaks in the chat output. Improved the descriptive handling of music videos. Added /memory command to let the default chatbot reminisce about past discussions - use it on your thoughts you wish. /batch now defaults to a /batch folder within your Musiclyse root folder. You can now scan tracks and music videos with a standalone album artwork image via --cover, or where something (eg: a music video) lacks cover artwork, a photo of a vocalist to determine vocalist identity better. Improved chat on question context recognition and recognising the user's language. Will now show at the start of each message when using the custom persona. Implemented safeguards to reduce the likelyhood of chatbot hallucinations (though it can still accept false corrections from a user). Improved the reliability of exports in a number of areas. Fixed some bugs in the genre check relabelling rules.
* 2026/11/09 - Musiclyse 0.7. Completely overhauled the built in chatbot functionality. It no longer accepts raw .JSON files and now instead relies on .txt export files, which contain the same data in LLM-prompted form, for much better efficiency and fluidity. It should feel a lot less stiff or "drunk" than it did before, and these files contain all of the same descriptive data about tracks. The new default chatbot is really fun and witty; you'll love it. You can now save and load conversations. Unsaved conversation text remains in RAM only, as was the case previously. Now uses Gemma 4 31B as the output LLM. Conversations should feel much more fluid than they did with Muse Glimmer, which sounded sort of drunk. You can now enter /load "" or '' and it will give you a dropdown of tracks you've analysed and exported to select from. Commands have been updated to reflect the overhauled chatbot. Further refined vocalist identity detection. Added a game mode - right now there are 4 games (they're custom LLM prompts that serve specific functions). 3 are different censo from historic contexts (the Brezhnev-era USSR, the US during McCarthyism and the explicit lyric panic of the 1980s) that you can test, while one is a tool designed to tell you if a song would likely be suitable for a pop hit today. Vastly strengthened the singer identity algorithm (it still relies heavily for ambiguous cases on metadata and the wiki database, though). Added MTG-Jamendo model for additional instrument detection details. MOSS-Music now gives additional passes to allow for additional instrument playing style or production details on some tracks. Fixed a number of small bugs. Personas now take a few seconds to be accepted (or declined). I introduced this safety check due to stumbling upon an unintended problem where /persona mode in the rewritten chat was bypassing Gemma's usual safety guardrails on who it would roleplay as. Typing /load ""/'' will now bring down a dropdown menu to make it easier for you to select your song(s). Fixed a problem where certain genres listings were defaulting to scripted examples; specific genre detection should now be better. Exporter scripts now contain more information about the production details of tracks via the listening_details section of .json analysis files. Audio from video files can now be analysed without the need to convert first. Musiclyse now supports video analysis alongside talking about the music of a video! "Thinking..." progress notices in the chat now disappear when the output begins generating. Unneccessary LLM-written changelogs have been removed from the public version, making the file sizes smaller. If you would like a copy with LLM notes for development purposes (under the terms of the MIT license), please contact me at rjdgourley@outlook.com and I'll send them over to you. Integrated the functionality of the export script inside the main script. Added SongFormer for improved section labelling. Timestamps and section labels should now be noticeably more accurate on many tracks. Made BPM fixes that were causing double speed detection on some tracks. Added a license disclaimer on the startup screen. Added a /help menu. You no longer need to start Ollama manually before launching the script - it will open, if a local Ollama server is not already running, when you launch Musiclyse.
* 2026/10/30 - Musiclyse 0.6.2. Brings major improvements to the export script, allowing for more in-depth and accurate conversations about tracks with general purpose LLMs. Fixes a number of minor bugs in the main script, but changes little in the song analysis pipeline.
* 2026/10/28 - Musiclyse 0.6.1. A patch that makes improvements to vocal identity recognition. If you already have 0.6 installed, you can simply copy the 0.6.1 main script and export files to the same folder and run as before without any reinstall needed. Some tracks where there is conflicting evidence may take a bit longer to resolve the vocalist identity.
* 2026/10/27 - Musiclyse 0.6. Now uses Python 3.11 (due to the end of Python 3.10 support). Replaced Music Flamingo with MOSS-Music as the listening model, which scores higher in benchmarks and is less prone to erratic hallucinations (being built on Qwen 3 8B instead of Qwen 2.5 7B). Mood and style detection should now be noticeably more detailed. This does require a different installation process to before. Noticeable improvements to timestamp and song section detection accuracy, as well as song key and BPM detection accuracy. Refined the .json-to-txt export script to take into account the updates and improvements made. Much improved genre classification. Fixed a number of memory caching and disk swap bugs that were causing high memory pressure on Macs with 64GB RAM. You should notice that songs process noticeably faster than in 0.5 (which brought down times noticeably from 0.4). Refinements to vocal identity detection. Implemented a system attempting to allow output LLMs to discuss music theory in a song based on the extracted MIDI and time signature information, notably things like chord progressions. Added a new install script that should make the software easier to setup.
* 2026/10/15 - Musiclyse 0.5. Makes various improvements from 0.4.
* 2026/09/03 - Musiclyse 0.4. Implemented Whisper transcription for lyrics, replacing Music Flamingo for this task (you will need to download a new model). Added CLAP embeddings to further help determine song similarity in comparisons (this also requires a new model). Further refined instrument and melody recognition capabilities. Improved song structure recognition with more accurate timestamps. Further refined vocalist recognition capabilities. Musiclyse can now talk about where instruments are in a track and output drum grooves. Implemented a flag in the script for full MIDI analysis (at the expense of using more tokens). Fixed an issue that was truncating the middle of the system prompts, reducing output accuracy (if your token context window is set too low, you will now see a warning about prompt truncation on startup). Fixed an issue that was causing all tracks to be treated as mono. Implemented mode detection for analysed songs. Improved custom persona functionality so that custom personas are much less likely to know about things they would not be aware of, while still being able to talk about topics they are aware of. Improved era detection for songs without metadata. Reduced the likelyhood of a couple of other Music Flamingo/Qwen 2.5 7B hallucination bugs. Wikipedia database lookup logic has been noticeably improved as a result of debugging (it uses the same database as 0.3), and now produces relevant results for both songs when comparing tracks. Fixed problems with guitar being wrongly identified as not present, and organ incorrectly identified. Fixed filename import and .json extension requirement issues with /loadcompare. Fixed Ollama caching problem to make long conversations faster (this may cause old messages to disappear from the context suddenly rather than "fade" away. Fixed a bug that caused the script to crash when loading a model without vision support, or when loading an invalid model. Fixed a problem whereby the script would crash on song or image import where running with a non-vision capable output LLM. Fixed a problem whereby the script would crash if a non-valid output model was defined.
* 2026/08/28 - Musiclyse 0.3. Larger Wikipedia database (optional). Proper database search implementation, meaning much less lookup latency. Vastly strengthened lyric transcription hallucinations in Music Flamingo's Qwen 2.5 7B (though may transcribe fewer lyrics). Improved song import context reasoning. Improved track instrument recognition. Improved multi-voice recognition. Improved genre recognition. Improved BPM recognition. Fixed issue with phantom instruments being detected on subsequent tracks without them where they were present in the first track of a conversation. Musiclyse can now talk about the loudness of music in LUFS as well as dynamics crest factor. Improved vocal age range classification logic. Fixed problem that was only analysing vocal range for first 30 seconds. Prevented the Wikipedia and native LLM logic bases from using their knowledge of an artist to influence their description of the style of an analysed song, while still being able to talk about the artist. Files can now be loaded and saved with spaces and non-standard characters. Batch saves now use an "Artist Name - Song Name" naming structure. Wikipedia context is now cleared on /clear command. Added /clearall command to also purge cached songs. You can now /listen and analyse a specified second range of a track for increased speed and accuracy. The batch processing crash issues on Macs with 64GB RAM have now been properly fixed. Fixed a problem where the LLM did not recognise other musicians that the model was capable of recognising from images mid-conversation. IMPORTANT NOTE - Due to how prone Music Flamingo was to hallucinating on lyric transcriptions, I have implemented strict transcription guardrails that now commonly result in it not outputting lyrics at all, so make sure your files have lyric metadata to allow the LLM to talk about lyrics on a track! I intend to implement an alternative transcription model on a future release.
* 2026/08/24 - Musiclyse 0.2. Adds Wikipedia database integration for much more reliable chats about artists, albums and songs. Omnizart processing logs are now hidden by default. Improved batch processing optimisations to make crashes on Macs with 64GB RAM less likely. Improved BPM and instrument recognition (though there may still be some minor accuracy issues). Overall a much better chat experience from the added bank of data. Is now set to use muse-glimmer:30b-mlx by default, which significantly improves LLM processing times on MacOS. If using Linux (or Windows if you can get it working), change to the non-MLX version or a different version.
* 2026/08/22 - Musiclyse 0.1. Beat, melody, genre, vocal, song key, scale and era analysis. There are currently some minor accuracy issues which I am hoping to improve. Will talk about the concept of the songs or compare and contrast two or more different songs. You can ask it anything you can ask a normal chatbot, and it will be able to bring songs into context with the chat. Supports image analysis (if used with an image-supporting model). LLMs can be swapped out easily in the script. Currently it is optimised for use with Muse Glimmer 30B; for less powerful systems Gemma 4 26B is recommended. Save your analysed song data to JSON files, then load them quickly in a new session. Run an overnight batch of songs to JSON files that can be fast loaded at a later time. Create your own personas and hear their opinions about songs.





## System requirements

Due to the nature of what it's doing, it's intended to be run on powerful machines with a good quality GPU and 64GB RAM or higher. Currently it's only been tested on MacOS, but it should be pretty easy to get running on Linux, and is potentially runnable on Windows. For users with less powerful machines, I'd advise swapping Gemma 4 31B for Gemma 4 26B A4B, which has reasonable knowledge but is not as resource heavy. Users with lower spec machines might benefit from installing a 4-8B model via Ollama. You can swap out the Ollama model by altering the "OLLAMA_MODEL" value with the exact name of your model.



# Installing Musiclyse 0.9.2 (macOS)

## What you need

- A Mac with Apple Silicon (M1 or later) running **macOS 14 Sonoma or later**. Musiclyse is built for Apple's own chips (its analysis runs PyTorch and TensorFlow on the Mac's GPU), and the PyTorch version it uses needs macOS 14; Intel Macs aren't supported.
- Plenty of memory and disk space. Musiclyse runs a large chat model and several analysis models on your own Mac; it is built for high-end machines. The downloads add up to roughly 60 GB: the chat model is about 20 GB, the listening model about 18 GB, the other analysis models about 6 GB, the Python packages several GB, and the heavy Wikipedia database about 8.3 GB once extracted.
- An internet connection for the first set-up (the models are downloaded once).

## 1. Install the Xcode Command Line Tools

Musiclyse needs Apple's Command Line Tools: they provide `git` (used to download some of the analysis code) and the C compiler that some Python packages are built with during installation (madmom, in particular). Without them the installer stops partway.

```
xcode-select --install
```

A window asks you to install the tools; click **Install** and wait for it to finish. Then check that they are in place:

```
xcode-select -p
clang --version
git --version
```

Each should print a path or a version, not an error.

- You don't need the full Xcode app. If you already have it, accept its licence once, or package builds can fail: `sudo xcodebuild -license accept`
- After a major macOS update, `git` or `clang` sometimes fails with "invalid active developer path". Run `xcode-select --install` again to fix it.

## 2. Install Homebrew

If you don't have Homebrew yet, install it from [brew.sh](https://brew.sh):

```
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

When it finishes, it prints "Next steps": run the commands it shows there (they add `brew` to your Terminal). Then check:

```
brew --version
```

## 3. Install Python 3.11, ffmpeg and Ollama

```
brew install python@3.11 ffmpeg ollama
```

Musiclyse needs Python **3.11** exactly (some of its packages don't support newer versions). Check it:

```
python3.11 --version
```

## 4. Download Musiclyse

Download the latest release from this repository's **Releases** page and unzip it, or clone the repository with `git clone`. Keep all the files together in one folder, for example `~/Documents/Musiclyse 0.9.2`: the `musiclyse-0.9.2*.py` files, `install_musiclyse.sh`, `install_songformer.sh`, `requirements.txt`, `musiclyse_style_setup.py` and `musiclyse_jamendo_setup.py`.

## 5. Download the Wikipedia database (recommended)

Musiclyse works without it, but the chat knows far more about artists with it, and it can help in vocalist identity detection during song scans.

- [Heavy version](https://github.com/Gourlish/Musiclyse-Wikipedia-Database/releases/tag/music_wiki_heavy-december2026): covers the most; about 13.69 GB once extracted.
- [Lite version](https://github.com/Gourlish/Musiclyse-Wikipedia-Database/releases/tag/music_wiki_lite-december2026): fewer topics, less storage.

The Heavy database comes as two 7-Zip files that are extracted together, while the Lite database is a single 7-Zip file. macOS can't open 7-Zip files natively, so install 7-Zip with Homebrew first:

```
brew install sevenzip
```

Put both files in one folder, go to that folder in Terminal, and extract them by naming the first file (use its exact name from the release page; keep the quotes):

```
7zz x "name-of-the-first-file"
```

Put the `music_wiki_heavy.db` it makes in the Musiclyse folder. If you use the lite version, put `music_wiki_lite.db` there instead and add this line to a file called `musiclyse-my-settings.py` in the same folder (create it if it isn't there):

```
WIKI_DB_PATH = "music_wiki_lite.db"
```

## 6. Create the Python environment

In Terminal, go to the Musiclyse folder (use your own path; keep the quotes if it has spaces) and create a virtual environment there:

```
cd ~/Documents/"Musiclyse 0.9.2"
python3.11 -m venv venv
source venv/bin/activate
```

Your prompt now starts with `(venv)`.

## 7. Run the installer

```
bash install_musiclyse.sh
```

It installs the Python packages (building madmom and a few others with the Command Line Tools from step 1), downloads the chat model through Ollama (starting Ollama just for that, and stopping it again afterwards) and the analysis models, and asks before each large download. You don't need to start Ollama yourself, now or later: Musiclyse starts it when it needs it, with the memory settings it uses. To use a different chat model, put `OLLAMA_MODEL = "its-exact-name"` in `musiclyse-my-settings.py` in the Musiclyse folder before you run the installer, and it downloads that one instead. It can also download the MAEST style model and install SongFormer, an optional extra that checks song structures; say yes to both if you have the space. Running it again is safe: it skips whatever is already there. At the end it lists anything that still needs doing.

## 8. Download the Omnizart models

With the environment still active:

```
omnizart download-checkpoints
```

## 9. Start Musiclyse

```
python musiclyse-0.9.2.py
```

When Ollama isn't already running, Musiclyse opens it in a Terminal window of its own, behind Musiclyse's window (if macOS asks whether Terminal may control Terminal, allow it). Leave that window open while you use Musiclyse; Ollama stops, and the window closes, when you leave Musiclyse. `OLLAMA_LAUNCH_MODE` in the settings file has other choices, such as keeping Ollama running after you leave, or keeping a log. Type `/check` to check the set-up (Ollama, the chat model, ffmpeg, the Wikipedia database and the analysis models), and `/help` for the commands.

Each time you come back to it later, open Terminal and run:

```
cd ~/Documents/"Musiclyse 0.9.2"
source venv/bin/activate
python musiclyse-0.9.2.py
```

## Moving from Musiclyse 0.9/0.9.1

Install 0.9.2 in a new folder as above, then copy these across from your 0.8 folder: `saved-songs`, `saved-audio`, `video-analysis`, `chats`, `memories.json` and your `musiclyse-my-settings.py` (if you have them), plus the Wikipedia database. Start Musiclyse and run `/songexport --all` once, so every song's export is written by the new version.

## If something goes wrong

- **"no virtual environment is active"**: run `source venv/bin/activate` in the Musiclyse folder first.
- **madmom fails to build, or "xcrun: error" / "invalid active developer path"**: the Command Line Tools are missing or need reinstalling; see step 1, then run `bash install_musiclyse.sh` again.
- **"python3.11: command not found"**: run `brew install python@3.11` and open a new Terminal window.
- **The chat says it can't reach Ollama**: Musiclyse normally starts Ollama itself. If it couldn't, start it with `ollama serve` in another Terminal window (or open the Ollama app) and try again.
- **A package fails to install with "requires macOS 14" or "no matching distribution" for torch**: the Mac needs macOS 14 Sonoma or later.
- **Not sure whether the downloads are still online?** Put `check_downloads.sh` in the Musiclyse folder and run `bash check_downloads.sh`: it asks each download address whether its file is still there, without downloading anything.



# Musiclyse 0.9.2 — Commands

Type `/help` in Musiclyse for the same list. Reanalysing is one file at a time: to analyse a whole folder again, delete its saves and run the batch command on it. Paths and names go in quotes; `""` opens a menu wherever a name is expected. The load commands take part of a name too: when it matches several, a menu opens and your choice goes back into the line, so you can finish your question. `/songexport`, `/audioexport` and the video analyse commands also take `--help`.

## Songs

| Command | What it does |
|---|---|
| `/songanalyse "song.m4a"` | Analyse one track (audio or video file) into `saved-songs/`. A track already saved is skipped. A song file whose tags hold no usable lyrics gets a warning first (adding them usually makes the scan quicker and more accurate); **Y** or **Return** goes ahead, **N** or **Esc** cancels. (0.9.1) |
| `/songreanalyse "song.m4a"` or `"name"` | Analyse it again and replace the save: a file, or a saved song by name (`""` for a menu), from its original file. One song at a time; the same lyrics warning as `/songanalyse`. (0.9) |
| `/songbatch [folder]` | Analyse every audio file in a folder, one at a time, skipping saved ones (default: the `songbatch` folder). Lists any songs it will scan without usable lyrics in their tags and asks once before starting. (0.9.1) |
| `/songexport` | Export saves for the chat into `saved-songs/llm-ready/`: only new or changed ones (added in 0.9). Music and hybrid video analyses export their songs themselves. (0.9.2) |
| `/songexport --all` | Export every save again (do this once after installing a new version). |
| `/songexport ""` | Choose songs to export from a menu. |
| `/songload "Artist - Title" [question]` | Load a song and ask straight away; several names load several songs. `""` opens a menu. `/songload`, `/audioload` and the video load commands can also come later in a line, after your question, with the names in quotes. |
| `/songformer` | SongFormer tools (setup check, self-test, compare), when SongFormer is installed. |

**Options for a single analysis** (not batches):

| Option | What it does |
|---|---|
| `--cover "image"` | An image to use as the cover. Also on `/musicvideoanalyse`, and after a song part of `/hybridvideoanalyse` (0.9.2). |
| `--photo "image"` | A photo of the artist (for a group, the lead singer), used only to help work out who sings. Also on `/musicvideoanalyse`, and after a song part of `/hybridvideoanalyse` (0.9.2). |
| `--language fr` | The language the lyrics are sung in, when Whisper gets it wrong. A code (`fr`), an English name (`French`) or the language's own name (`Français`); capitals and accents don't matter. (0.9) |

**Export options:** `--level brief | standard | plus | high | full` (how much detail; `plus` is a good everyday choice), `--wiki` (add Wikipedia background), `--combine "name.txt"` (all the songs in one file, with a side-by-side comparison), `--all`. `--level` is for `/songexport` only: the songs of music and hybrid videos are exported at `plus` (the `MUSICVIDEO_EXPORT_LEVEL` setting). (0.9.2)

## Recordings that aren't songs (new in 0.9)

| Command | What it does |
|---|---|
| `/audioanalyse "file"` | Transcribe and describe one recording (talk, interview, podcast, a video's soundtrack) into `saved-audio/`. Takes `--language`. |
| `/audioreanalyse "file"` or `"name"` | Analyse it again (`""` for a menu). One recording at a time. |
| `/audiobatch [folder]` | Every audio or video file in a folder (default: the `audiobatch` folder). At the end it names any recordings saved without a transcript because that step failed (0.9.2); `/audioreanalyse "name"` does one again. |
| `/audioexport` | Export analyses for the chat: only new or changed ones, or `--all`. |
| `/audioload "name" ["name 2" …] [question]` | Load one or several recordings to chat about. |

## Videos (new in 0.9)

| Kind | Analyse | Batch | Load | What's analysed |
|---|---|---|---|---|
| Silent video | `/silentvideoanalyse` | `/silentvideobatch` | `/silentvideoload` | the pictures only |
| Music video | `/musicvideoanalyse` | `/musicvideobatch` | `/musicvideoload` | the song, then the pictures |
| Audio video | `/audiovideoanalyse` | `/audiovideobatch` | `/audiovideoload` | the sound, then the pictures |
| Hybrid video (0.9.2) | `/hybridvideoanalyse` | — | `/hybridvideoload` | the sound, each song part, then the pictures |

| Command | What it does |
|---|---|
| `--fps 2`, `--name "My video"` | Common analyse options; `/silentvideoanalyse --help` lists all (`/musicvideoanalyse --help` and `/hybridvideoanalyse --help` also list their own options). Analyses can be stopped and resumed. |
| `/musicvideoanalyse "video"` | Analyses the song, then the pictures, and now also exports the song for the chat; `/musicvideoload` makes the export if it's missing or older than the song's save. (0.9.2) |
| `--artist "Artist" --title "Title"` | Added to `/musicvideoanalyse`: the song is saved as "Artist - Title", with those tags, instead of what the file's own tags give (without `--name`, the video takes that name too). `--title` alone keeps the artist the file gives; `--artist` needs `--title`. (0.9.2) |
| `/hybridvideoanalyse "video" --music 0:45-3:58 ["Artist - Title"]` | A video with songs in some stretches and other sound (speech, other music, quiet) in the rest. Each `--music <from>-<to>` is a song; `--snippet <from>-<to>` is part of a song. Give as many parts as you like. After a part's times come, optionally, its name in quotes or `--artist` and `--title`, and `--cover` and `--photo` (one of each per part). The whole sound is analysed as an audio video's is, each part as a song, and the pictures as a video's. The sound and songs are exported for the chat; everything not named stays the sound's. Also takes `--language`. (0.9.2) |
| `/hybridvideoload "name" [question]` | Load a hybrid video's pictures, sound and songs together; `""` opens a menu. Each song's sections are also given in video time. Works anywhere in a line. A video analysed as a music or audio video too stays loadable with those commands. (0.9.2) |
| `--check-fps` | Added to `/silentvideoanalyse`, `/musicvideoanalyse`, `/audiovideoanalyse` or `/hybridvideoanalyse`: show the video's frame rate, length and frames, and analyse nothing. (0.9.2) |
| `--gif-fps 10` | Added to `/silentvideoanalyse` or `/silentvideoload` for an animated GIF: its frame rate instead of its own timing (`0` goes back to its own timing). On an analysis already made, only the timing changes; a GIF already in the conversation comes again with its new timing. Not in batches. (0.9.2) |
| `/frame "video" 0:37 [question]` | Attach the still nearest a time. A number (`12`) picks a frame; a letter (`B`) up to three stills of Person B. |
| `/videostills "video"` | Save and open a contact sheet of the stills the chat sees. |
| `/stills 24` | Videos loaded from now on come with that many stills (0–256); with videos already loaded, it adds the stills each is missing. `/stills` shows the number, `/stills default` goes back to the settings. (0.9) |
| `--stills 24` | Added to a video load command: that many stills for that load only, e.g. `/silentvideoload "video" --stills 24`. (0.9) |
| Several videos | `/silentvideoload`, `/musicvideoload` and `/audiovideoload` take several names in quotes, as `/songload` does, e.g. `/audiovideoload "clip a" "clip b" question`; so does `/hybridvideoload` (0.9.2). |
| Animated GIFs (0.9.2) | `/silentvideoanalyse` and `/silentvideobatch` analyse an animated GIF picture by picture (up to 64 different pictures) at its own timing; a batch skips GIFs that aren't animated. |
| `/videoframe "video" 0:37`, `/videoembed "video"`, `/videostrip "video"` | Report tools: show a frame, embed older images, write a text-only copy. A video's name or its report's path; `""` opens a menu. |

Videos and animated GIFs can't be used in games.

## The chat

| Command | What it does |
|---|---|
| *(any message)* | Ask about what's loaded. **Return** sends; **Shift+Return** (or **Ctrl+J**) starts a new line, so a message can have several paragraphs, and pasted text stays on the prompt until you press Return. Commands count only in the first paragraph, pictures in any. (0.9.2) Drag in an image, or type its path or web address, in any message. An animated GIF is shown to the chat as its pictures (up to 32 different ones) with their timing, so it can follow the motion; not in games. (GIFs 0.9.2) |
| *(name an artist)* | In the default chat, a message that names a musician, a band or an actor brings a short background card about them from the local Wikipedia database, and a line under the message says so. Ask about their songs, or about an actor's films and television, and the titles that the database has come too. At most 2 new artists a message, each once in a conversation. A song loaded without Wikipedia background brings a card about its artist with your first question after it. Not for custom characters or games; `ARTIST_CARDS = False` turns it off. (0.9.2) |
| `--gif-fps 10` | After a GIF's path in a message: show it at that frame rate instead of its own timing (`0`: its own timing). (0.9.2) |
| `--check-fps` | After a picture's or video's path in a message: show its frame rate (for a GIF, also its frames, length, shortest and longest frame times and looping). Nothing is sent or added to the conversation. (0.9.2) |
| `/lookup` | At the start or end of a message: background from the local Wikipedia database. Asking again about an article already in the conversation adds only what it doesn't have yet. (0.9) |
| `/lookup-search "Title"` | Add Wikipedia articles by title. |
| `/lookup-full-search "Title"` | As `/lookup-search`, but adds each article whole (**f** in a `/lookup-search` menu does the same). |
| `/lookup-full` | As `/lookup`, but adds whole articles. Not recommended: they can fill much of the context window and slow replies. |
| `/think` | At the start or end of a message: let the model think before answering. |
| `/deeptalk` | At the start or end of a message: one long, continuous answer (a story, an essay …), written in parts. Say how long, e.g. "write a 10,000 word story". Keeps the current character's voice; not in games. A refusal, a short answer or a question back comes once, as the whole answer. (0.9) With a custom character, the piece keeps its voice, opinions and limits: prose without headings, lists or beat grids unless you ask for them. |
| `/quiet` | Added to `/songload` or `/audioload`, or (0.9.2) to `/musicvideoload`, `/audiovideoload` or `/hybridvideoload`: load without a reply. |
| `/undo` | Remove your last message and everything it added. The first `/undo` of a session asks before going ahead, because redrawing the window clears everything in it from before Musiclyse started. (0.9.1) |
| `/clear` | Clear the conversation, keep what's loaded (typed on its own). |
| `/clearall` | Clear everything (typed on its own). |
| `/chatsave [name]` | Save the conversation (with its songs, recordings, videos and images) to `chats/`. |
| `/chatload` | Resume a saved conversation from a menu. |
| `/memory [topic]` | Save a short memory for future chats (shown first to keep, edit or cancel). |
| `/memory list` | Read or delete your saved memories. |
| `/memory on` | Bring saved memories into new conversations (into one that opens with a picture, once you talk about something else). |
| `/memory off` | Stop bringing them in (they're kept). |
| `/memory status` | Whether memories are on for the default character, or for the saved character you're using. |
| `/memory check` | The memory setting of the default character and every saved character, in a list (**Enter** turns one on or off). |
| `/again` | A new reply to your last message: the last reply and everything it added are discarded and your message is sent again (an analysis or export isn't repeated). (0.9) |
| `/help` | The full command list. |
| `/about` | Show the start-up header again (version, credits and links). (0.9.1) |
| `/exit` or `/quit` | Leave Musiclyse (typed on its own). |

**Keys** (0.9): **Ctrl-C** stops a reply, a load or an analysis and puts your message back on the line to send again or edit (nothing from it stays in the conversation); at the prompt it quits. **Ctrl-D** clears what you're typing. **Up** and **Down** go back through the lines you sent; in a message long enough to fill the window, they move through its own lines first (0.9.2). **Tab** completes command names and, inside quotes, the names of songs, recordings and videos.

## Finding and hearing your songs (new in 0.9)

| Command | What it does |
|---|---|
| `/songfind key "F# minor" tempo 70-80` | Find saved songs by any mix of `key`, `tempo`, `genre`, `style`, `year`, `artist`, `title`, `album` or words; choosing one puts `/songload "…"` on your line. |
| `/similar "Artist - Title"` | The 10 saved songs most like it (by sound, then tempo, key and genre), in the same menu. |
| `/play "name" 1:23` | Play part of a saved song, recording or video's sound on the Mac: 15 seconds from 1:23, `1:23 30` for 30 seconds, `0:55-1:05` for a stretch, or a section (`chorus 2`). Ctrl-C stops it. |
| `/library` | Statistics on what you've analysed and exported: songs, recordings and videos of each kind, and the songs' keys, tempos, genres, styles and decades. |
| `/check` | Check the set-up: Ollama, the chat model, ffmpeg, the Wikipedia database, the analysis models (changes nothing). |
| `/sessionsettings` | Switch some settings for this session only (a menu); `/sessionsettings NAME True` or `reset`. |

## Characters

| Command | What it does |
|---|---|
| `/persona description` | The chat becomes that character (checked first by the default assistant). `/persona reset` goes back; `/persona` on its own says which character is on and whether it has a picture. |
| `/image-persona "image"` | Straight after a character is approved, before you send anything: one picture of how the character looks. The picture is checked first (one person or character, nothing explicit, a human who looks 18 or over); a declined one can be replaced. The picture gives looks and outfit; the description decides everything else. (0.9.1) |
| `/personasave ["name"]` | Save the current character (with its picture, if it has one) under that name, or a name it asks for (not in games); its replies are then labelled with that name. (0.9; pictures 0.9.1) |
| `/personaload` | Menu of saved characters: **Enter** loads, **d** deletes, **e** renames, **p** shows and edits the description. Characters with a picture are marked "(image based persona)" and their picture is checked again. Starts a fresh conversation. (0.9) |
| `/game` | Play one of the built-in characters. `/game-exit` leaves it. |

## Tools outside the chat

| Command | What it does |
|---|---|
| `python musiclyse-0.9.2-compare.py "before" "after"` | Compare two folders of exports (for example, your songs exported by two versions) and print what changed, section by section. `-o report.txt` saves the report; `--words` marks the changed words within a line; `--only "text"` compares only matching files. Changes nothing. (0.9.1) |



# User configurable settings flags in Musiclyse 0.9.2

These are the user configurable flags in Musiclyse 0.9.2. These are in the settings script file. The developer flags are in their own script and should not be altered by ordinary users.

## Command line

| Usage | Description |
|---|---|
| `python musiclyse-0.9.2.py` | Start the chat. |
| `python musiclyse-0.9.2.py "saved-songs/llm-ready/plus-no-wiki/Artist - Title.txt"` | Start with an export already loaded. An audio file given here is not analysed: a note says to use `/songanalyse`. |
| `python musiclyse-0.9.2-export.py [files or folder] [options]` | The exporter: turns saved `.json` song analyses into `.txt` exports for chatting. `/songexport` runs it from inside the chat, and it can also be run outside Musiclyse (see **Export options**). |
| `--batch-one`, `--batch-one-analyze`, `--batch-one-finish`, `--audio-one`, `--video-one`, `--omnizart-prefetch` | Internal: the separate processes the analyses and batches run in. Not normal start-up options. |

## In-chat commands

| Command | Description |
|---|---|
| **Songs** | |
| `/songanalyse <audio file>` | Analyse one track (audio or video file) and save it to `saved-songs/`; skipped if already saved. Before scanning a song file (not a video) whose tags hold no usable lyrics, it says that adding them first usually makes the scan quicker and more accurate, and waits for a key: Y or Return goes ahead, N or Esc cancels (`SONG_LYRICS_TAG_WARNING`). |
| `/songreanalyse <audio file or "name">` | Analyse it again, replacing its save: a file, or a saved song by name (empty quotes: a menu), analysed from its original file. One song at a time: a folder is refused. The same lyrics warning as `/songanalyse`. |
| `--cover "image"` / `--photo "image"` | Add to `/songanalyse`, `/songreanalyse` or `/musicvideoanalyse`, or straight after a song part's times on `/hybridvideoanalyse` (one of each per part; `HYBRID_PART_IMAGES`) (one track at a time): an image to use as the cover, or a photo of the artist to help work out who sings (the photo isn't saved). |
| `--language fr` | Add to `/songanalyse`, `/songreanalyse`, `/musicvideoanalyse`, `/audioanalyse`, `/audioreanalyse`, `/audiovideoanalyse` or `/hybridvideoanalyse` (not the batches): the language Whisper hears — a code (`fr`), English name (`French`) or the language's own name (`Français`). Capitals and accents don't matter. |
| `/songbatch [folder]` | Analyse every audio file in a folder (skips saved ones); with no folder, the `songbatch` folder beside the script. Before starting, it lists the songs it will scan whose tags hold no usable lyrics and asks once whether to go ahead (`SONG_BATCH_LYRICS_TAG_WARNING`). |
| `/songexport [files or folder] [options] [--all]` | Export saves for chatting. No path: the saves not yet exported, or changed since (`--all`: every one). Empty quotes choose songs from a menu; `/songexport --help` lists the options. `--level` is for `/songexport` only: music and hybrid video song exports use `MUSICVIDEO_EXPORT_LEVEL` (`VIDEO_EXPORT_LEVEL_OPTION`). |
| `/songload "Artist - Title" ["Artist 2 - Title 2" …] [question]` | Load one or several exports (or a combined export) to chat about; `/songload ""` opens a menu. It can also come later in a line, after the question, with the names in quotes. |
| `/songfind [key K] [tempo T] [genre G] [style S] [year Y] [artist A] [title T] [album A] [words]` | Find saved songs by any mix of these (`key "F# minor"`, `F#m` or `Gb`; `tempo 120` means within 3 BPM, `70-80` a range, and half or double time counts; `year 1976`, `1980-1989`, `1980s` or `80s`; words on their own are looked for in the artist, title and album; `genre` is the genre the chat has for the song -- its export's Style line, or what the exporter would write for a song not exported yet -- and `style` the style model's finer styles). The matches open in a menu with each song's key, tempo, genre and year; choosing one puts `/songload "…"` on the line, or `/songexport` for a song not exported yet. Nothing goes into the conversation. |
| `/similar "Artist - Title"` | The 10 saved songs most like it -- mainly by the sound fingerprint in its analysis (CLAP), then tempo (half and double time counted), key (the same, relative, neighbouring or parallel key) and shared styles (the genres the chat has) -- each with a short reason, in the same menu as `/songfind`. Empty quotes choose the song. |
| `/play "name" [start] [seconds]`, `/play "name" <section>` | Play part of a saved song, recording or video's sound: 15 seconds from the start time (`1:23`), or the given length (`1:23 30`), or a stretch (`0:55-1:05`), or a section of a saved song as its analysis names it (`chorus`, `chorus 2`, `verse 3 part 2`). macOS's `afplay` plays a temporary copy ffmpeg cuts from the original file, deleted afterwards; Ctrl-C stops it. Says so when the original file has moved or the analysis doesn't record it. Empty quotes open a menu; the one chosen goes on the prompt as `/play "…"` to add a time or a section. Ctrl-C also stops `/songfind`, `/similar`, `/library` and `/check` while they work. |
| **Audio (speech and other sound that isn't a song)** | |
| `/audioanalyse <audio or video file>` | Analyse a recording's sound — speech with a transcript, how the voices sound, background music and other sounds — into `saved-audio/`. |
| `/audioreanalyse <file or "name">` | Analyse it again, replacing its save: a file, or a saved recording by name (empty quotes: a menu). One recording at a time: a folder is refused. |
| `/audiobatch [folder]` | Analyse every audio or video file in a folder; with no folder, the `audiobatch` folder. At the end it names any recordings saved without a transcript because that step failed; `/audioreanalyse "name"` does one again. |
| `/audioexport ["name" …] [--all]` | Export audio analyses for chatting. No name: those not yet exported, or changed since (`--all`: every one). |
| `/audioload "name" ["name 2" …] [question]` | Load one or several audio exports to chat about; empty quotes open a menu. Like `/songload`, it can also come later in a line. |
| **Videos** (not in games) | |
| `/silentvideoanalyse "<video>" [options]` | Analyse a video's pictures only; saves a resumable report in `video-analysis/`. |
| `/musicvideoanalyse "<video>" [options]` | Analyse a music video's song, then its pictures, and export the song for the chat (`MUSICVIDEO_AUTO_EXPORT`). `--artist "Artist" --title "Title"` name the song (`VIDEO_SONG_NAME_OPTIONS`). |
| `/audiovideoanalyse "<video>" [options]` | Analyse a video's sound (as `/audioanalyse`), then its pictures. |
| `/hybridvideoanalyse "<video>" --music <from>-<to> ["Artist - Title"] [--snippet <from>-<to> …] [options]` | A video with songs in some stretches and other sound in the rest: analyse the whole sound (as `/audiovideoanalyse`), each `--music` stretch as a song (`--snippet`: part of a song), then the pictures; everything not named stays the sound's. After a part's times: optionally its name in quotes, or `--artist` and `--title`, and `--cover` and `--photo`. The sound and songs are exported for the chat (`HYBRIDVIDEO_COMMANDS`). |
| `/hybridvideoload "name" ["name 2" …] [question]` | Load one or several hybrid videos' pictures, sound and songs together; each song's sections are also given in video time. Empty quotes open a menu; it can come anywhere in a line. |
| `/silentvideoload`, `/musicvideoload`, `/audiovideoload` `"name" ["name 2" …] [question]` | Load one or several videos to chat about (with their song or sound); empty quotes open a menu. Loading lists the stills the chat model sees. `/musicvideoload` makes the song's export when it is missing or older than the song's save (`MUSICVIDEO_AUTO_EXPORT`). `/audiovideoload` names the videos it leaves out because their pictures and their sound can't be confirmed as coming from the same file, and says how to pair them again. |
| `/silentvideobatch`, `/musicvideobatch`, `/audiovideobatch` `[folder] [options]` | Analyse every video in a folder; videos already done are skipped. `/silentvideobatch` also analyses animated GIFs and skips GIFs that aren't animated (`VIDEO_GIF_FRAMES`). |
| `--gif-fps N` | After an animated GIF's path in a chat message, or on a `/silentvideoanalyse` or `/silentvideoload` line: its frame rate instead of its own timing (0: its own timing). On an analysis already made only the timing changes; a GIF already in the conversation comes again with its new timing. Not in batches (`GIF_FPS_OPTION`). |
| `--check-fps` | After a picture's or video's path in a chat message, or on `/silentvideoanalyse`, `/musicvideoanalyse`, `/audiovideoanalyse` or `/hybridvideoanalyse`: show its frame rate, and send or analyse nothing (`GIF_CHECK_FPS`). |
| `/frame <loaded video name> <index, time or person> [question]` | Attach saved stills to a question: a frame number (from 0), a video time such as `0:37`, or a person from the video's "Who's on screen" list (`A` or `"Person A"`: up to 3 stills of them). |
| `/videostills "name"` | Save and open a contact sheet of the stills the chat model sees with a video. |
| `/stills [number|default]` | How many stills the videos loaded from now on come with (0 up to `VIDEO_CHAT_MAX_STILLS`, 256 by default; `default` goes back to the usual number); with videos already loaded, it adds the stills each is missing. |
| `--stills N` | Add to a video load line: that load comes with N stills (0 up to `VIDEO_CHAT_MAX_STILLS`), for that load only. |
| `/videoframe "name" <time> [question]` | Show the retained frame nearest a video time. A video's name or its report's path; empty quotes open a menu. |
| `/videoembed "name"` | Embed an older report's saved JPEGs without rescanning. A video's name or its report's path; empty quotes open a menu. |
| `/videostrip "name"` | Write a text-only copy of a report (no frame images) for sharing. A video's name or its report's path; empty quotes open a menu. |
| **Chat** | |
| `/quiet` | Add to `/songload`, `/audioload`, `/musicvideoload`, `/audiovideoload` or `/hybridvideoload` to load without a reply. On a line with only `/silentvideoload` it is taken off (a silent video load without a question doesn't reply anyway). |
| Artist cards | When a message to the default chat names a musician, a band or an actor, a short background card about them from the local Wikipedia database goes with it by itself, and a line says so (`ARTIST_CARDS`): at most 2 new artists a message, each once in a conversation. Ask about their songs, or about an actor's films and television, and the titles that the database has go with the question too (`ARTIST_CARD_SONGS`, `ARTIST_CARD_FILMS`). A song loaded without Wikipedia background brings a card about its artist with your first question after it (`ARTIST_CARD_WITH_SONGS`). Not for custom personas or games. |
| `/lookup` | Add to any prompt (also with the load commands) to look up background in the local Wikipedia database. Without a database, a line says so and your question still goes to the chat. |
| `/lookup-search "Title" ["Title 2" …] [question]` | Add Wikipedia articles by title: each phrase opens a menu of the titles that contain it, to choose one or confirm the only one, then the line comes back for Enter. |
| `/lookup-full-search "Title" ["Title 2" …] [question]` | As `/lookup-search`, but adds each article whole rather than the parts that fit the question (`f` in a `/lookup-search` menu does the same). An article too long for one message goes in as consecutive parts; articles that wouldn't fit in the context window are refused, with their sizes. |
| `/lookup-full` | As `/lookup`, but adds its articles whole -- not recommended: up to `WIKI_MAX_ARTICLES` (6) whole articles can fill much of the context window and slow replies. |
| `/think` | Add to any prompt to let the chat model think before answering (slower). |
| `/deeptalk` | Add to any prompt for one long, continuous answer -- a story, an essay, a review -- of the length the prompt asks for ("a 10,000 word story"), in the chat's usual voice (a custom persona keeps its voice, opinions and limits). Works with the load commands, `/think`, `/lookup`, images and `/frame`; not in games. |
| `/memory [topic]`, `/memory list \| on \| off` | Save a short memory of this conversation for future chats; read, delete, or turn memories on or off. The default persona and each saved persona have their own. Saved memories come into a new conversation at its start; into one that opens with a picture, once you talk about something else. |
| `/memory status` | Whether memories are on for the default persona, or for the saved persona in use. |
| `/memory check` | The memory setting of the default persona and every saved persona, with how many memories each has, in a list (Enter turns one on or off). |
| `/clear` / `/clearall` | Clear the conversation (loaded exports kept) / clear everything. Each on its own: with anything after it, nothing is cleared. |
| `/undo` | Remove your last message and everything it added; repeat to go further back. When that message had made the conversation outgrow the context window, the oldest messages that were left out stay out (a line says how many), until there is comfortable room for them again. The first `/undo` of a session asks first, because redrawing the window clears everything in it from before Musiclyse started: Y or Return goes ahead, N or Esc goes back with nothing undone (`UNDO_FIRST_WARNING`). |
| `/again` | A new reply to your last message: the last reply and everything it added are removed (as `/undo` does) and the message is sent again exactly as typed. The old reply stays on the screen but is gone from the conversation and from saved chats. It never runs an analysis or an export again. |
| `/chatsave [name]` / `/chatload [name]` | Save the conversation to `chats/` (songs, recordings, videos, images and the transcript; without a name, update its current save or make one named with the date and time) / resume one (alone: a menu). |
| Images | Drag an image file into the window (or type its path or web address) in any prompt to show it to the chat. A message that names a file that can't be read as a picture isn't sent: a line names the file, and the message goes back on the prompt. An animated GIF goes as its different pictures (up to `GIF_CHAT_MAX_FRAMES`) with their timing, not in games (`GIF_FRAMES_IN_CHAT`). |
| **Characters and games** | |
| `/persona <description>` / `/persona reset` | Chat as a custom character (checked by the default assistant first) / return to the default assistant. `/persona ""` opens the saved personas, as `/personaload` does; `/persona` on its own shows the current persona and whether it has a picture. |
| `/image-persona "image"` | On the first line after a custom persona is approved, before anything is sent: a picture of how the character looks (a path or web address). The picture is checked first: it is declined if it is explicit, if the chat wouldn't engage with it in an ordinary conversation, if it doesn't show one person or character, or if it shows a real or drawn human who doesn't look 18 or over; a declined picture can be replaced until the first message. The picture gives looks and outfit only; the description decides everything else. |
| `/personasave ["name"]` | Save the current persona, with its picture if it has one: under that name straight away, or under a name it asks for. "Default persona" can't be used. |
| `/personaload` | Choose a saved persona from a menu, A to Z: Enter loads, `d` deletes (with its memories), `e` renames, `p` shows or edits the prompt. Personas with a picture are marked "(image based persona)", and their description and picture are checked again before loading. Not in games. |
| `/game` / `/game-exit` | Play a game with a built-in character / leave it (clears everything). |
| **Other** | |
| `/library` | Statistics on what has been analysed and exported: songs (and those not exported yet), recordings, videos of each kind, and the spread of keys, tempos, genres, styles and decades. On screen only. |
| `/check` | A report on Musiclyse's set-up: Ollama and the chat model, the context window, image costs, ffmpeg, afplay, the Wikipedia database and its index, the analysis models, the folders. Changes nothing. |
| `/sessionsettings`, `/sessionsettings NAME True|False`, `/sessionsettings reset` | Switch some on/off settings for this session only: a menu (Enter switches one), one by name, or all back to the settings files' values. Only settings that take effect at once and don't touch the analysis, the exports, the persona or the prompts are offered. The settings files are never written. |
| `/help` | Show the list of commands. |
| `/about` | Show the start-up header again (the logo, version, credits and links), without the command list. |
| `/debug` | Show the last message sent to the chat model (for development). `/debug memory` shows the memory notes in the conversation, what the last own-view check found and the last notes made on a picture. |
| `/wikidelete …`, `/songformer …` | Only when `WIKI_DELETE_COMMAND` / `SONGFORMER_SLASH_COMMAND` is `True` (off by default). |
| `/exit` or `/quit` | Leave Musiclyse (typed on its own; plain `exit` or `quit` only says so). |

Commands are typed at the start of a line and on their own unless their description says otherwise. `/songload`, `/audioload`, the video load commands, `/lookup-search` and `/lookup-full-search` can also come later in a line, with the names in quotes; `/think`, `/deeptalk`, `/lookup` and `/lookup-full` count at the start or end of a line (or next to another command). Tab finishes a command's name, and inside double quotes the name of a song, recording or video the command takes; pressed twice it lists the choices (`TAB_COMPLETION`). The load commands take part of a name too: when it matches several, a menu opens and your choice goes back into the line, to finish the question (`LOAD_NAME_MENUS_RETURN`). Ctrl-C stops what is running and puts the line back; at the prompt itself it quits. Ctrl-D clears what you're typing. Names with spaces go in quotes (`"…"` or `'…'`); a lone apostrophe, as in *what's*, is never a quote mark. The old 0.8 names (`/analyse`, `/load`, `/export`, `/videoload` …) say what the command is called now (`COMMAND_OLD_NAMES`).

**Messages of several paragraphs** (`PROMPT_PARAGRAPHS`). Return sends a message, and Shift+Return (or Ctrl+J) starts a new line in it. Pasted text stays on the prompt until you press Return, line breaks included. Commands count only in the first paragraph; a picture can be in any of them. If a later line starts with a command, you're asked before the message is sent. Several commands pasted together, one on each line and nothing else, run one after the other. Up and Down go back through the lines you sent; in a message long enough to fill the window, they move through its own lines first. One message can carry about 120,000 characters: when it is longer, its middle is left out, and a line says so (`CHAT_LONG_MESSAGE_NOTICE`).

## Export options (exporter script and `/songexport`)

| Option | Description |
|---|---|
| `[files, folders or patterns]` | `.json` saves, folders or glob patterns; default: the `saved-songs` folder. |
| `--all` | `/songexport` only: export every save again, not just the new or changed ones. |
| `--level {brief,standard,plus,high,full}` | Detail depth (default `standard`): plus adds the tune phrase by phrase; high adds every note; full gives the notes as timed event lists. |
| `-o DIR`, `--out-dir DIR` | Output folder (default: `llm-ready` next to each input), with a `{level}-wiki` or `{level}-no-wiki` subfolder. |
| `--max-tokens N` | Trim the lowest-priority sections until the file fits (approximate). |
| `--ext {txt,md}` | Output extension. |
| `--combine FILE` | Write all inputs into one file with a side-by-side comparison. A name without an ending gets one. It replaces an earlier export of that name, but no other file. |
| `--no-lyrics`, `--max-lyrics-chars N` | Leave lyrics out / limit their length. |
| `--raw-notes` | Also list every transcribed note and drum hit. |
| `--cover`, `--copy-cover` | Include the cover-art description / copy the cover image beside the export. |
| `--stdout` | Print instead of writing files. |
| `--wiki` / `--no-wiki` | Add Wikipedia background, or not (default `--no-wiki`). |
| `--wiki-db PATH`, `--wiki-scope {full,core}`, `--wiki-debug`, `--wiki-artist NAME` | Which database, how much background, debugging, and the artist for untagged files. |
| `--persona-mode {auto,default}` | `auto` adds the custom-persona knowledge rule (default). |
| `--version` | Show the exporter's version. |

## Video options (the video analyse commands and batches)

| Option | Description |
|---|---|
| `--name NAME` | Display and folder name (otherwise asked for). |
| `--song "Artist - Title"` | The song save to pair a silent video with. |
| `--offset SECONDS` | Video time minus song time. |
| `--fps N` | Frames sampled per second (e.g. `--fps 1`; up to 10). |
| `--frames-per-request N` | Frames sent to the model per request (e.g. 8). |
| `--artist "Artist" --title "Title"` | `/musicvideoanalyse`, and after each part of `/hybridvideoanalyse`: the song's artist and title (saved as "Artist - Title"); `--title` alone keeps the artist the file gives (`VIDEO_SONG_NAME_OPTIONS`). |
| `--music <from>-<to>`, `--snippet <from>-<to>` | `/hybridvideoanalyse`: a stretch that is a song, or part of a song (as many as you like). |
| `--gif-fps N` | `/silentvideoanalyse` with an animated GIF: its frame rate (0: its own timing). |
| `--check-fps` | Show the video's frame rate and analyse nothing. |

Further options (`--model`, `--endpoint`, `--max-side`, `--scene-threshold`, `--max-frames`, `--num-ctx`, `--reply-tokens`, `--keep-alive`, `--output-root`) are listed by `/silentvideoanalyse --help`. `/musicvideoanalyse --help` and `/hybridvideoanalyse --help` also list their own options.

## User settings (`musiclyse-0.9.2-settings.py`)

Grouped as in the settings file.

### Display and console

| Variable | Default | Description |
|---|---|---|
| `FRIENDLY_PROCESSING_DISPLAY` | `True` | Progress messages during an analysis replace one another on a single status line. False: each one is printed on a line of its own. |
| `SHOW_OMNIZART_LOGS` | `False` | True: Omnizart's and TensorFlow's own log messages are shown while the stems are transcribed into notes. False: they are hidden. |
| `CONSISTENT_TEXT_COLOR` | `True` | The stage timing table, and the exporter's and SongFormer helper's own messages when /songexport and /songformer run them, in the default yellow (colour terminals only). False: those messages keep their own colours. The song and video analysis are the same either way. |
| `PRINT_STAGE_TIMING` | `True` | Print a per-stage timing table after each song analysis |
| `PERSONAL_SETTINGS_FILE` | `"musiclyse-my-settings.py"` | A file of your own changed settings, beside the scripts, read on top of this file every time a script starts -- name it without a version, and the settings in it carry over to every new build. Write each one as here (NAME = value), one per line. Each script takes the ones in its own part of this file, in place, so settings worked out from them follow; a name that isn't a setting here (misspelt, or removed in a later build) gets a warning and is left out. "" (or no such file): only this file is read. |

### Ollama and the chat model

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_URL` | `"http://localhost:11434/api/chat"` | Where Ollama's chat API is (the address Ollama listens on). |
| `OLLAMA_NUM_CTX` | `180000` | The context window, in tokens: the chat model's when CHAT_NUM_CTX_BY_MODEL doesn't set one, and the default for the analysis's own Ollama requests. Ollama sets aside memory for the whole window. |
| `OLLAMA_SUPPORTS_IMAGES` | `True` | Whether the chat model takes pictures. False: no pictures are sent to it (attached images, cover art, video stills), and cover art isn't described. |
| `OLLAMA_MODEL` | `"gemma4:31b"` | Or "gemma4:26b" as an alternative |
| `OLLAMA_INTERACTIVE_KEEP_ALIVE` | `"30m"` | How long Ollama keeps the chat model in memory after each chat reply (Ollama's keep_alive, such as "30m"). None: Ollama's own default. |
| `CHAT_ANSWER_WAIT_S` | `3600` | How many seconds the chat waits for Ollama to begin a reply. A very long conversation that Ollama has to read from the start can take more than 15 minutes. When the time is over, the chat says so and nothing is sent again. Ctrl-C stops the waiting at any time. A time such as "30m" or "1h" can be given too; less than a minute counts as a minute. (Used with CHAT_SLOW_ANSWER_KEEPS_CHAT in the development settings.) |
| `UNLOAD_CHAT_MODEL_ON_EXIT` | `True` | Leaving Musiclyse, however it is left, asks Ollama to unload the chat model at once, instead of keeping it in memory for OLLAMA_INTERACTIVE_KEEP_ALIVE after the last reply. False: the chat model stays loaded for that time. |
| `OLLAMA_LAUNCH_MODE` | `"window_closes"` | How Musiclyse starts Ollama when none is running at startup. Each choice says whether Ollama is shown, whether its output is saved, and whether it stops when Musiclyse ends. "off": Musiclyse doesn't start Ollama: you start it yourself; "background": hidden; nothing saved; stopped when Musiclyse ends; "background_log": hidden, with its output (what an Ollama window shows) saved in OLLAMA_LAUNCH_LOG (logs/ollama.log next to this script), started afresh each launch; stopped when Musiclyse ends; "log_window": hidden, with that log shown live in its own Terminal window; Ollama stops and the window closes when Musiclyse ends; "window": Ollama runs in its own Terminal window, like starting it by hand; nothing saved; left running after Musiclyse ends (close the window to stop it); "window_closes": Ollama runs in its own Terminal window; nothing saved; it stops and the window closes when Musiclyse ends (the default); "window_log": Ollama runs in its own Terminal window, and what it shows is also saved in OLLAMA_LAUNCH_LOG, started afresh each launch; left running after Musiclyse ends (close the window to stop it). An Ollama that is already running (one you started, the Ollama app, or one left from an earlier session) is used as it is, and this setting doesn't apply. The window modes are for macOS; elsewhere "window_closes" acts as "background" and the others as "background_log". "window" gives the behaviour of earlier versions. An override file next to this script, named after it with "-ollama-override.py" in place of ".py" (musiclyse-0.9.2-ollama-override.py), can set this and OLLAMA_LOG_WINDOW instead. |
| `OLLAMA_LAUNCH_ENV` | `{ "OLLAMA_FLASH_ATTENTION": "1", "LLAMA_ARG_…` | The settings Ollama is started with (the same as starting it by hand with these variables). Prompt cache off and 4 checkpoints only change what the engine keeps in memory for reuse, not what the model writes. |
| `OLLAMA_LAUNCH_LOG` | `"logs/ollama.log"` | The log for "background_log", "log_window" and "window_log". A relative path is inside the folder this script is in (next to saved-songs), so the default is logs/ollama.log there. |
| `OLLAMA_LOG_WINDOW` | `"behind"` | Where the Terminal window of "log_window", "window_closes" or "window_log" goes when it opens: "behind" Musiclyse's window, or "minimized" into the Dock (click it there to watch). Any other value counts as "behind". "window" doesn't use this setting. |

### Chat, commands and menus

| Variable | Default | Description |
|---|---|---|
| `MAX_WRITER_IMAGES_PER_TURN` | `8` | Images actually sent to Ollama in one request |
| `IMAGE_RETAIN_LAST_N_MESSAGES` | `8` | When images are dropped (CHAT_KEEP_IMAGES), how many messages later each goes |
| `MAX_WRITER_HISTORY_MESSAGES` | `80` | Non-chat helper requests only; chat uses its context budget |
| `MAX_EXPLICIT_IMAGE_BYTES` | `2_000_000` | A picture you attach in the chat that is larger than this (in bytes), or in a format the chat model can't take, is converted to a smaller JPEG before it is sent. |
| `EXPLICIT_IMAGE_MAX_DIMENSION` | `1568` | Larger/unsupported images are converted, not rejected |
| `CHAT_RESUME_MAX_TOKENS` | `None` | Saved chats retain the full archive; this caps the window used when resuming. None uses the model window. Counts are estimated, with reply space reserved. |
| `CHAT_KEEP_IMAGES` | `"auto"` | Whether the chat keeps images in the conversation instead of dropping each one IMAGE_RETAIN_LAST_N_MESSAGES messages later. Dropping one changes the start of the conversation, so the model has to re-read everything after it; Ollama's MLX engine needed that (it can't reuse its cache past an image), its llama.cpp engine (GGUF models) doesn't. "auto": keep them on GGUF models, drop them on others. True: always keep. False: always drop. |
| `CHAT_TRIM_HISTORY` | `True` | When the conversation no longer fits the chat model's context, its oldest messages are removed in one go instead of a few more every turn (which makes the model re-read the whole conversation on every reply). The conversation keeps CHAT_TRIM_TARGET of its own share of the room -- what loaded exports and looked-up background leave free -- so each trim takes its oldest quarter. Loaded exports and looked-up background are never removed. False: a few more of the oldest messages are removed every turn. |
| `CHAT_TRIM_TARGET` | `0.75` | When the conversation no longer fits the chat model's context, its oldest messages are removed in one go instead of a few more every turn (which makes the model re-read the whole conversation on every reply). The conversation keeps CHAT_TRIM_TARGET of its own share of the room -- what loaded exports and looked-up background leave free -- so each trim takes its oldest quarter. Loaded exports and looked-up background are never removed. False: a few more of the oldest messages are removed every turn. |
| `CHAT_LONG_MESSAGE_NOTICE` | `True` | One message can carry about 120,000 characters (less on a small context window). When a message you type or paste is longer, its middle is left out, and a line says so and how much. False: it is left out without a word. |
| `CHAT_NUM_CTX_BY_MODEL` | `{"gemma4:31b": 180000, "gemma-4-31b:latest":…` | The chat's context window for particular chat models. Ollama sets aside memory for the whole window when it loads a model, so a big dense model at OLLAMA_NUM_CTX can fill the Mac's memory and swap. Each entry is part of a model name (case and punctuation are ignored, so "gemma4" matches "gemma4:31b" and "hf.co/unsloth/gemma-4-31B-it-GGUF:Q8_K_XL") and the window to use; the first match wins, and a model with no match uses OLLAMA_NUM_CTX. At 65536 the chat holds about 157k characters of conversation, about three plus-level exports. Only the chat uses this; scans keep their own windows. Empty: every chat model uses OLLAMA_NUM_CTX. Example: CHAT_NUM_CTX_BY_MODEL = {"gemma4": 65536} |
| `LOAD_REPLIES_BY_DEFAULT` | `True` | A /songload with no question (and an export named when Musiclyse starts) gets a reply straight away; add /quiet to a /songload to skip it. False: loading never replies on its own. |
| `CHAT_THINKING` | `False` | Whether chat models that can think before answering do so. False: they answer straight away, and /think in a prompt lets that one reply think first. True: they always think. None: Musiclyse doesn't say, and the model or Ollama decides. Models that can't think are not affected. Scans are not affected either way. |
| `ANALYSE_FLAG` | `"/songanalyse"` | Analyse one audio file into saved-songs/ (skipped if already saved). The song commands are named /songanalyse, /songreanalyse, /songbatch, /songexport and /songload (0.8: /analyse, /reanalyse, /batch, /export and /load; see COMMAND_OLD_NAMES). |
| `REANALYSE_FLAG` | `"/songreanalyse"` | Analyse one audio file again, replacing its save |
| `BATCH_FLAG` | `"/songbatch"` | Analyse every audio file in a folder into saved-songs/ |
| `LOAD_FLAG` | `"/songload"` | Load one or more export .txt files (single or combined) into the chat |
| `LOOKUP_FLAG` | `"/lookup"` | In any prompt: look up background in the local Wikipedia database |
| `LOOKUP_SEARCH_FLAG` | `"/lookup-search"` | Wikipedia articles chosen by title (LOOKUP_SEARCH_COMMAND) |
| `WIKI_DELETE_FLAG` | `"/wikidelete"` | Articles to leave out of a clean copy (WIKI_DELETE_COMMAND) |
| `CLEAR_FLAG` | `"/clear"` | Wipe the conversation; loaded exports and looked-up background are resent |
| `CLEAR_ALL_FLAG` | `"/clearall"` | Wipe everything, including loaded exports and looked-up background |
| `PERSONA_FLAG` | `"/persona"` | Set / show / reset the chat's custom character |
| `PERSONA_SAVE_FLAG` | `"/personasave"` | Save the current persona (with its picture, if it has one) under a name (PERSONA_SAVE_COMMANDS) |
| `PERSONA_LOAD_FLAG` | `"/personaload"` | Choose a saved persona from a menu (PERSONA_SAVE_COMMANDS) |
| `IMAGE_PERSONA_FLAG` | `"/image-persona"` | The name of the /image-persona command: give a just-approved custom persona a picture (IMAGE_PERSONA_COMMAND). |
| `MUSICVIDEO_ANALYSE_FLAG` | `"/musicvideoanalyse"` | Music videos: the song and the pictures analysed from one file, and loaded together (MUSICVIDEO_COMMANDS, section 21) |
| `MUSICVIDEO_LOAD_FLAG` | `"/musicvideoload"` | The name of the /musicvideoload command. |
| `SILENTVIDEO_ANALYSE_FLAG` | `"/silentvideoanalyse"` | A video's pictures on their own (without its sound) are analysed with /silentvideoanalyse and loaded with /silentvideoload (0.8: /videoanalyse and /videoload; see COMMAND_OLD_NAMES). /videoframe, /videoembed, /videostrip and /frame work on any video's report and keep their names. |
| `SILENTVIDEO_LOAD_FLAG` | `"/silentvideoload"` | The name of the /silentvideoload command. |
| `AUDIOVIDEO_ANALYSE_FLAG` | `"/audiovideoanalyse"` | Analyse a video's sound (as /audioanalyse), then its pictures. Videos with speech or other sound that isn't a song (AUDIOVIDEO_COMMANDS, section 21), and folders of videos (VIDEO_BATCH_COMMANDS, section 21) |
| `AUDIOVIDEO_LOAD_FLAG` | `"/audiovideoload"` | Load a video's pictures and its sound's export together |
| `HYBRIDVIDEO_ANALYSE_FLAG` | `"/hybridvideoanalyse"` | Analyse a video's sound, its song parts and its pictures (HYBRIDVIDEO_COMMANDS, section 21) |
| `HYBRIDVIDEO_LOAD_FLAG` | `"/hybridvideoload"` | Load them together |
| `SILENTVIDEO_BATCH_FLAG` | `"/silentvideobatch"` | /silentvideoanalyse every video in a folder |
| `MUSICVIDEO_BATCH_FLAG` | `"/musicvideobatch"` | /musicvideoanalyse every video in a folder |
| `AUDIOVIDEO_BATCH_FLAG` | `"/audiovideobatch"` | /audiovideoanalyse every video in a folder |
| `AUDIO_ANALYSE_FLAG` | `"/audioanalyse"` | Analyse one file's sound into saved-audio/ (skipped if already saved). Speech and other non-song audio (AUDIO_COMMANDS, section 23) |
| `AUDIO_REANALYSE_FLAG` | `"/audioreanalyse"` | Analyse it again, replacing its save |
| `AUDIO_BATCH_FLAG` | `"/audiobatch"` | Analyse every audio or video file in a folder into saved-audio/ |
| `AUDIO_EXPORT_FLAG` | `"/audioexport"` | Turn audio analyses into .txt exports for the chat |
| `AUDIO_LOAD_FLAG` | `"/audioload"` | Load audio exports into the chat |
| `EXPORT_FLAG` | `"/songexport"` | Turn song saves into .txt exports for the chat (EXPORT_COMMAND) |
| `SONGFORMER_FLAG` | `"/songformer"` | SongFormer's own tools (SONGFORMER_SLASH_COMMAND, section 13) |
| `HELP_FLAG` | `"/help"` | List every command (HELP_COMMAND) |
| `ABOUT_FLAG` | `"/about"` | The name of the /about command: show the start-up header again (ABOUT_COMMAND). |
| `COMMAND_OLD_NAMES` | `"message"` | What a command's name before 0.9 does -- the song commands' /analyse, /reanalyse, /batch, /export and /load, and the video commands' /videoanalyse and /videoload: "message": nothing runs, and a message gives the name the command has now; True: the command runs, with a note (once a session) giving its name now; False: only the names above work. An old name that is a command's name now (one you set above) is left as it is. |
| `COMMAND_LIST_GROUPED` | `True` | The command list (at start-up and with /help) puts its lines under headings: songs, audio, silent videos, music videos, any video, chat, characters and games, and other. False gives 0.8's list, in its order (with the 0.9 names, and the audio commands after the video ones). |
| `SILENTVIDEO_MENU_NOTE` | `True` | The menu /silentvideoload "" opens says at its top that videos loaded with it come without their sound (no audio or music). False: no such note. |
| `PERSONA_CONFIRM_FULL` | `True` | The "Persona set to:" confirmation shows the whole description you typed (False: only its first 160 characters / first line). |
| `HELP_COMMAND` | `True` | /help, typed on its own, lists every command (the start-up list). False: no /help command (the list is still shown at start-up). |
| `ABOUT_COMMAND` | `True` | /about, typed on its own, shows the start-up header again (the logo, version, credits and links), without the command list; it is listed by /help. False: no /about command. |
| `GAME_FLAG` | `"/game"` | Choose a game (a built-in character) from a menu |
| `GAME_EXIT_FLAG` | `"/game-exit"` | Leave the game (clears everything) for the default chat |
| `QUIET_FLAG` | `"/quiet"` | Add to a /songload or /audioload, or to a /musicvideoload, /audiovideoload or /hybridvideoload, to load without a reply |
| `THINK_FLAG` | `"/think"` | Add to a prompt to let the chat model think before this reply |
| `DEBUG_FLAG` | `"/debug"` | Show the last message sent to the chat model (not listed in /help) |
| `DEEPTALK_COMMAND` | `True` | /deeptalk, added anywhere in a prompt (with any load command, /think, /lookup, images or /frame), asks for one long, continuous answer -- a story, an essay, a review -- of about the length the prompt asks for ("a 10,000 word story"), else DEEPTALK_DEFAULT_WORDS. The default chat or the custom persona writes it in its usual voice: the system prompt is not changed, only a note is added to the prompt itself. When the chat model stops before the piece is finished, Musiclyse asks it to carry on where it stopped (hidden messages, added to the end of the conversation only, so Ollama reuses what it has read and nothing is read again), and the parts are shown as one answer. At the length asked for it is asked to bring the piece to its end. Not in games. /undo removes the whole answer. Musiclyse plans the length instead of the chat model: the piece is asked for in parts of about DEEPTALK_PART_WORDS words -- the first starts it and stops without concluding, each next one carries on into new ground without concluding, and only the last brings it to its ending -- so the chat model can't end it early. Blank lines at the very end of a part are shown only when more text follows. False: no such command; the word is sent to the chat model as typed. |
| `DEEPTALK_FLAG` | `"/deeptalk"` | The name of the /deeptalk command. |
| `DEEPTALK_DEFAULT_WORDS` | `3000` | The length when the prompt doesn't say one |
| `DEEPTALK_MAX_WORDS` | `20000` | The most a prompt can ask for (a larger number is taken as this) |
| `DEEPTALK_MAX_PARTS` | `30` | The most replies one /deeptalk answer is made of |
| `DEEPTALK_PART_WORDS` | `1500` | About how much of the piece each reply is asked for |
| `DEEPTALK_PLAN` | `True` | DEEPTALK_PLAN: a /deeptalk piece longer than one part starts with a hidden plan -- the sections (for a story, its beats and a cast-and-setting line) covering everything the prompt asks for, with their lengths -- and each part writes the next sections of it; only the last part concludes. The notes also ask for the shape the prompt asks for (headings, lists, listings with times; a story stays prose unless it asks for chapters) in the persona's own voice, full paragraphs that each add something new, no restating, and continuity with the piece and the conversation. The plan is kept in the conversation but never shown. If it can't be read, the piece is written in plain parts. False: every piece is written in plain parts. |
| `DEEPTALK_CONTINUING_STATUS` | `True` | The status shown in the pauses between the parts of a /deeptalk answer is "Continuing..." (only there: every other reply, and the first part of a /deeptalk answer, show "Thinking..."). False: "Thinking..." there too. |
| `DEEPTALK_FORMS` | `True` | DEEPTALK_FORMS (with DEEPTALK_PLAN): the plan gives each section a form -- prose, list, table or code block -- so a listing the prompt asks for (a song's structure with times, a tracklist) is written as an actual list, one line per item, and a track's beats, when the prompt asks to see them, are copied from the exports in code blocks as in an ordinary reply. The notes also say that a longer piece doesn't add knowledge (a character covers what it would know, in its own words), and each part starts straight in, with a linking sentence only where it flows naturally. False: the plan gives no forms, and the notes don't add these points. |
| `DEEPTALK_TURN_TOKENS` | `True` | After a /deeptalk answer, the token line's reply figure counts the whole piece (all its parts and the plan), not only its last part; "this turn" still shows how much of the context window the conversation uses after it. False: the last part's figures only. |
| `STORY_NAMES_FIT` | `True` | Story names. STORY_NAMES_FIT (with DEEPTALK_PLAN): the hidden plan of a /deeptalk story gives each main character as "name (born YEAR, where they grew up)", the name chosen last: a first name that was common for people of that sex born then and there, and a surname common there (in an invented world, names that fit its own cultures); names the request or the conversation already gives are kept. False: the plan's cast is listed without birth years or places, and the names are left to the chat model. |
| `STORY_NAMES_CHECK` | `True` | STORY_NAMES_CHECK (with DEEPTALK_PLAN): when the plan's cast uses a name in STORY_STOCK_NAMES (a first name or a surname, whole words, any case) that the conversation hasn't already used, one hidden message asks for just those characters to be renamed, before any of the story is written. False: no such check. |
| `STORY_STOCK_NAMES` | `["Elara", "Thorne", "Vance", "Kaelen", "Kael…` | STORY_NAMES_CHECK (with DEEPTALK_PLAN): when the plan's cast uses a name in STORY_STOCK_NAMES (a first name or a surname, whole words, any case) that the conversation hasn't already used, one hidden message asks for just those characters to be renamed, before any of the story is written. False: no such check. |
| `STORY_NAMES_NOTE` | `True` | STORY_NAMES_NOTE: a request for a story that isn't planned (an ordinary reply, or a /deeptalk piece written in one reply or without DEEPTALK_PLAN) gets a short note on the same lines about made-up characters' names, added to that message only (never to the system prompt; not in games). False: no such note. |
| `STORY_HABIT_NAMES` | `["Elias", "Leo"]` | Real names the chat model tends to reach for by habit; the note on made-up characters' names asks for them only where one genuinely fits the time and place. |
| `DEEPTALK_STOP_ON_SHORT_PART` | `True` | A part far shorter than it was asked for (under DEEPTALK_SHORT_PART_SHARE of it: a refusal, a one-line answer, a question back) is the answer -- no more parts are asked for. Each False: that check isn't made, and the answer goes on to its next parts. |
| `DEEPTALK_STOP_ON_REPEAT` | `True` | A later part whose opening mostly repeats the parts before it isn't shown or kept, and no more parts are asked for (a refrain or a callback in a story isn't enough). Each False: that check isn't made, and the answer goes on to its next parts. |
| `DEEPTALK_REPEAT_LOOKS_FURTHER` | `True` | DEEPTALK_REPEAT_LOOKS_FURTHER: when a later /deeptalk part's opening repeats what came before, it is held back until it either goes on with something new -- a part that begins by going over the end of the last one, then carries on: the whole part is shown, as without DEEPTALK_STOP_ON_REPEAT -- or ends still repeating (then it isn't shown or kept, and the answer ends there). False: the opening alone decides, so a part that only begins by repeating is stopped. |
| `DEEPTALK_UNPLANNED_REPLY_IS_ANSWER` | `True` | When the chat model answers a long /deeptalk request's hidden planning step with something short that isn't a plan at all (a refusal, a short answer, a question back -- under DEEPTALK_SHORT_PART_SHARE of a part's words), that reply is shown as the answer and no parts are asked for. A plan that is only set out unusually (numbered sections, say), or a long reply, still goes on to the parts. False: parts are asked for anyway, and the model can reply about the "part" it was asked for. |
| `DEEPTALK_SHORT_PART_FIRST_ONLY` | `True` | DEEPTALK_STOP_ON_SHORT_PART looks at the first part only, so a later part that is short on purpose (a poem, a verse) never ends a piece. False: every part is looked at. |
| `IMAGE_COSTS_AT_STARTUP` | `True` | CHAT_IMAGE_TOKENS_CALIBRATE's measuring (once after Ollama or the model is updated) happens at start-up, before the first prompt, not when the first message is sent. False: the measuring happens when the first message is sent. |
| `IMAGE_COSTS_LEAVE_TYPING` | `True` | The test pictures for that measuring are made without ffmpeg reading the keyboard. False: ffmpeg reads the keyboard and swallows what is typed while it runs. |
| `VIDEO_NAME_EXACT_FIRST` | `True` | A video name that is exactly one saved video's name loads that video, even when other videos' names contain it (as songs and recordings already do); otherwise other names are matched as usual. False: a menu of every video it's part of. |
| `PROMPT_STARTS_FRESH_LINE` | `True` | Each "You:" prompt starts at the left edge of a line, even when something was left on the line before it (such as text typed while Musiclyse was busy). Before, the prompt could start part-way along a line, and the line editor then misplaced the text: Backspace could print "You:" again and the left arrow could take the cursor to the line above. False: the prompt starts wherever the cursor is. |
| `TYPE_AHEAD_HIDDEN` | `True` | What you type while Musiclyse is busy (thinking, replying, loading) isn't shown until the next prompt, where it appears after "You:" ready to edit -- instead of being printed wherever the cursor was. Every prompt and menu shows typing as usual, and the terminal is put back as it was when Musiclyse ends. False: what you type is printed wherever the cursor is. |
| `TYPE_AHEAD_NO_KEY_ICON` | `True` | While Musiclyse is busy (with TYPE_AHEAD_HIDDEN), the terminal also reads keys one at a time, so macOS Terminal doesn't take it for a password prompt and show its key icon. Typing ahead works the same, and the terminal is put back exactly as it was. Each False turns it off: the command doesn't exist, Tab doesn't complete Musiclyse's commands or names, and with TYPE_AHEAD_NO_KEY_ICON False macOS Terminal may show its key icon while Musiclyse is busy. |
| `AGAIN_COMMAND` | `True` | /again: your last reply is discarded (as /undo does) and your last message is sent again for a new reply. The old reply stays on the screen above but is gone from the conversation. It never runs an analysis or an export again. Needs UNDO_COMMAND. Each False turns it off: the command doesn't exist, Tab doesn't complete Musiclyse's commands or names, and with TYPE_AHEAD_NO_KEY_ICON False macOS Terminal may show its key icon while Musiclyse is busy. |
| `AGAIN_FLAG` | `"/again"` | The name of the /again command. |
| `CHECK_COMMAND` | `True` | /check: a report on Musiclyse's set-up (Ollama, the chat model, ffmpeg, the Wikipedia database, the analysis models, the folders); it changes nothing. Each False turns it off: the command doesn't exist, Tab doesn't complete Musiclyse's commands or names, and with TYPE_AHEAD_NO_KEY_ICON False macOS Terminal may show its key icon while Musiclyse is busy. |
| `CHECK_FLAG` | `"/check"` | The name of the /check command. |
| `SESSIONSETTINGS_COMMAND` | `True` | /sessionsettings: switch some on/off settings for this session only (a menu, or /sessionsettings NAME True\|False; /sessionsettings reset). The settings files are never written, so Musiclyse starts with their values next time. Each False turns it off: the command doesn't exist, Tab doesn't complete Musiclyse's commands or names, and with TYPE_AHEAD_NO_KEY_ICON False macOS Terminal may show its key icon while Musiclyse is busy. |
| `SESSIONSETTINGS_FLAG` | `"/sessionsettings"` | The name of the /sessionsettings command. |
| `PLAY_COMMAND` | `True` | /play "name" [start] [seconds] or /play "name" <section>: plays part of a saved song, recording or video's sound through macOS's afplay (PLAY_DEFAULT_SECONDS from the start time, or a whole section of a saved song). Ctrl-C stops it. Each False turns it off: the command doesn't exist, Tab doesn't complete Musiclyse's commands or names, and with TYPE_AHEAD_NO_KEY_ICON False macOS Terminal may show its key icon while Musiclyse is busy. |
| `PLAY_FLAG` | `"/play"` | The name of the /play command. |
| `PLAY_DEFAULT_SECONDS` | `15` | See PLAY_COMMAND: /play "name" [start] [seconds] or /play "name" <section>: plays part of a saved song, recording or video's sound through macOS's afplay (PLAY_DEFAULT_SECONDS from the start time, or a whole section of a saved song). Ctrl-C stops it. |
| `TAB_COMPLETION` | `True` | Tab finishes a command's name, and inside double quotes the name of a song, recording or video the command takes; pressed twice, it lists the choices. Read at start-up. Each False turns it off: the command doesn't exist, Tab doesn't complete Musiclyse's commands or names, and with TYPE_AHEAD_NO_KEY_ICON False macOS Terminal may show its key icon while Musiclyse is busy. |
| `SONGFIND_COMMAND` | `True` | /songfind: saved songs by key, tempo, genre, style, year, artist, title, album or words, in a menu; choosing one puts /songload (or /songexport) on the prompt. Each False turns it off: the command doesn't exist, Tab doesn't complete Musiclyse's commands or names, and with TYPE_AHEAD_NO_KEY_ICON False macOS Terminal may show its key icon while Musiclyse is busy. |
| `SONGFIND_FLAG` | `"/songfind"` | The name of the /songfind command. |
| `SIMILAR_COMMAND` | `True` | /similar "name": the saved songs most like one of them (by sound, then tempo, key and styles), in the same kind of menu. Each False turns it off: the command doesn't exist, Tab doesn't complete Musiclyse's commands or names, and with TYPE_AHEAD_NO_KEY_ICON False macOS Terminal may show its key icon while Musiclyse is busy. |
| `SIMILAR_FLAG` | `"/similar"` | The name of the /similar command. |
| `LIBRARY_COMMAND` | `True` | /library: statistics on what has been analysed and exported (on screen only). Each False turns it off: the command doesn't exist, Tab doesn't complete Musiclyse's commands or names, and with TYPE_AHEAD_NO_KEY_ICON False macOS Terminal may show its key icon while Musiclyse is busy. |
| `LIBRARY_FLAG` | `"/library"` | The name of the /library command. |
| `PLAY_MENU_TO_PROMPT` | `True` | /play "" (or a name that matches several things), with no start time or section: the thing chosen from the menu goes on the prompt as /play "name", ready for a start time (and seconds) or a section, instead of playing from the start at once. Each False turns that change off; what happens then is given in its note. |
| `TOOLS_CHAT_GENRES` | `True` | /songfind, /similar and /library use each song's genre as the chat has it: the Style line of its export, or, for a song not exported yet, the genre the exporter would give it (worked out with the exporter's own code, read-only). Before, they used the style model's raw reading, which the analysis's checks can overrule. "style" still searches the style model's finer styles. Each False turns that change off; what happens then is given in its note. |
| `CHAT_HOWTO_NEW_COMMANDS` | `True` | The default chat's notes on how to use Musiclyse (used only when you ask how the software works) also describe /again, /songfind, /similar, /play, /library, /check, /sessionsettings and Tab completion. Nothing else in its instructions changes, and custom characters and games don't get the notes. False: the notes don't describe them. Each False turns that change off; what happens then is given in its note. |
| `DEEPTALK_PERSONA_OPINIONS` | `True` | DEEPTALK_PERSONA_OPINIONS: with a custom persona on, a /deeptalk piece keeps the character's own opinions and tastes about the music, not only their way of talking: the hidden plan is asked to be the character's plan (what each part says about the music is their own view, not a neutral overview), and each part, and the request for it, says to keep their opinions as in their other replies. Only notes on the /deeptalk messages change; the persona's prompt doesn't, and the default chat's /deeptalk is unchanged. False: the notes ask only for the character's way of talking. |
| `CTRL_C_RETURNS_TO_PROMPT` | `True` | Ctrl-C while Musiclyse is working on a line you sent -- a reply (a partial reply is never kept), a load, an analysis, a lookup -- stops it, takes back out of the conversation everything that line added (as /undo does) and puts the line back on the prompt to send again or edit. Ctrl-C at the prompt still quits. False: Ctrl-C quits Musiclyse. What already stopped on Ctrl-C keeps its own way: /deeptalk keeps the parts it had finished; recording and video analyses stop with their own note; a /songbatch keeps the songs it finished. Each False turns that change off; what happens then is given in its note. |
| `CTRL_D_CLEARS_LINE` | `True` | Ctrl-D clears the whole line being typed, at any prompt; on an empty line it does nothing, and it doesn't close menus. Type /exit or /quit, or press Ctrl-C at the prompt, to leave. False: Ctrl-D on an empty "You:" line quits Musiclyse, and Ctrl-D closes menus. |
| `PLAY_RANGES` | `True` | /play "name" 0:55-1:05 plays that stretch (as 0:55 10 does). False: only a start time and a number of seconds. Each False turns that change off; what happens then is given in its note. |
| `CHAT_HOWTO_KEYS` | `True` | The default chat's how-to notes also say what Ctrl-C and Ctrl-D do and that /play takes a range; nothing else in its instructions changes. False: the notes don't say these. Each False turns that change off; what happens then is given in its note. |
| `DEEPTALK_PERSONA_KNOWLEDGE` | `True` | DEEPTALK_PERSONA_KNOWLEDGE: with a custom persona on, a /deeptalk piece keeps the character's limits on technical detail and musical vocabulary (the rules custom personas already have) for the whole piece: the hidden plan has no section the character couldn't write, and listings or beat grids come only as far as the character would give them -- the /deeptalk notes no longer ask for them in full regardless. The persona's prompt doesn't change; the default chat's /deeptalk is unchanged. False: the /deeptalk notes ask for listings and beat grids in full, whatever the character. |
| `DEEPTALK_LIST_TIMES_NEED_LOADS` | `True` | DEEPTALK_LIST_TIMES_NEED_LOADS: in a planned /deeptalk piece, a section written as a list is asked for one line per item; the example of a song's structure (each line its time range, the section's name and a note) is given only when a song, recording or video is loaded. With nothing loaded there are no measured times, and the example led the model to set unrelated lists out as made-up song timelines. Default chat and custom personas alike. False: the example always given. |
| `DEEPTALK_ONE_LINE_PLAN` | `True` | A /deeptalk plan of only one section, in the plan's own layout ("heading \| about N words \| ..."), is taken as a plan and the piece is written. False: it is shown as if it were the answer. Each False turns that change off; what happens then is given in its note. |
| `DEEPTALK_PERSONA_FORMS_ON_REQUEST` | `True` | With a custom persona, a /deeptalk piece has list, table or beat-grid sections only when the request asks for one (words such as list, table, timestamps, beat grid, tracklist, timeline); otherwise it is all prose. The persona's prompt and the default chat's /deeptalk are unchanged. False: such sections wherever the plan gives them. Each False turns that change off; what happens then is given in its note. |
| `DEEPTALK_PERSONA_HEADINGS_ON_REQUEST` | `True` | With a custom persona, a /deeptalk piece has headings only when the request asks for that kind of writing (essay, article, report, review, guide, chapters, headings, sections ...); otherwise it is continuous prose, as the character would write it. The default chat's /deeptalk is unchanged. False: headings wherever the plan gives them. Each False turns that change off; what happens then is given in its note. |
| `ANALYSIS_CHILD_QUIET_CTRL_C` | `True` | Ctrl-C during a song analysis stops its child process without printing a traceback (the stop message is shown either way). False: the traceback is printed too. Each False turns that change off; what happens then is given in its note. |
| `PERSONA_LABEL_NAMES` | `True` | A custom persona's replies are labelled "Musiclyse (name)" while its description is saved (from the moment /personasave saves it), else "Musiclyse (unsaved custom persona)"; only the screen changes. False: every custom persona's replies are labelled with CHAT_PERSONA_SPEAKER. Each False turns that change off; what happens then is given in its note. |
| `UNDO_KEEPS_EARLIER_WINDOW` | `True` | UNDO_KEEPS_EARLIER_WINDOW: when /undo redraws the window (UNDO_REDRAWS_SCREEN), the text from before the last /clear, /clearall, /chatload, persona or game change is shown again above the conversation, so only the turn undone disappears. False: the redraw shows the current conversation only. |
| `PERSONA_MEMORIES` | `True` | PERSONA_MEMORIES: each saved custom persona (one whose replies are labelled "Musiclyse (name)") keeps memories of its own, as the default chat does: /memory saves one, /memory list reads or deletes them, /memory on and off switch them for that persona only, and its new conversations get them as a note. They're kept under its name in PERSONA_MEMORY_FILE, apart from the default chat's: renaming the persona moves them, editing its prompt or replacing it under the same name keeps them, and deleting it deletes them (the question says how many). Unsaved custom personas and games have none (a saved persona with an /image-persona picture has its own, like any saved persona). False: memories in the default chat only. |
| `PERSONA_MEMORY_FILE` | `""` | "" = persona-memories.json beside this script |
| `PERSONA_LONG_DESCRIPTIONS` | `True` | PERSONA_LONG_DESCRIPTIONS: a custom persona's description can be any length that fits in the chat model's context window together with Musiclyse's own instructions (at OLLAMA_NUM_CTX 180,000, about 177,000 characters); one that doesn't is refused with how far over it is. Saved chats with such a persona load. False: at most 4,000 characters. |
| `MEMORY_IN_GAME_MESSAGE` | `True` | MEMORY_IN_GAME_MESSAGE: /memory in a game says memories can't be saved there and to leave the game with /game-exit. False: it suggested /persona reset, which doesn't work in a game. |
| `LOAD_COMMANDS_ANYWHERE` | `True` | LOAD_COMMANDS_ANYWHERE: /songload and /audioload also work later in a line, after a question, when a quoted name follows them ("Who is Dex Marlow? /songload "Dex Marlow - Lantern Bay"" loads the song and asks the question); without a quoted name there they are part of the message ("How do I use /songload?" is a question). A line starting with one also takes more names of the same command later in it; the two together on one line are refused. False: only at the start of a line; later in it, they are sent to the chat as text. |
| `VIDEO_LOADS_NEED_QUOTES` | `True` | VIDEO_LOADS_NEED_QUOTES: /silentvideoload, /musicvideoload, /audiovideoload and /frame, later in a line (after other words), count only when a quoted name follows them -- /frame also with the name of a loaded video -- so a question that mentions one goes to the chat. Among the commands at the start of a line, nothing changes. False: anywhere, taking the next word as the name. |
| `COMMAND_LATER_ASK` | `True` | COMMAND_LATER_ASK: a line that doesn't start with a command but has one later that only works at the start of a line (/persona, /memory ...) asks "<command> only works at the start of a line. Send this to the chat as it is? (y/n)": y sends it as a normal message, anything else doesn't (in a terminal the line comes back to change). False: sent without a word. |
| `FLAGS_AT_LINE_EDGES` | `True` | FLAGS_AT_LINE_EDGES: /think, /deeptalk and /lookup (and /lookup-full) count only as the first or the last word of a line, or next to another command or the quoted names after one; in the middle of a sentence they are part of the message, with a note saying so. False: anywhere. |
| `PROMPT_PARAGRAPHS` | `True` | PROMPT_PARAGRAPHS: a message can have several paragraphs. At the "You:" prompt, Shift+Return (macOS), Option+Return or Ctrl+J starts a new line and Return sends; pasted text stays on the prompt, line breaks included, until Return. The arrows and Backspace work across the lines, Up and Down still go through the lines you sent, and Ctrl-D clears the whole message. A long message has the whole window while you write it, and Up and Down move through it first. A saved persona's description (p in /personaload) is edited the same way. False: the line editor of Python's readline, one line at a time, with your own key settings for it. |
| `PROMPT_UP_DOWN_FROM_LINES` | `0` | PROMPT_UP_DOWN_FROM_LINES: how many lines a message needs, as shown on the screen (a wrapped paragraph counts by the rows it takes), for Up and Down to move through its lines; Up on the first line then brings back an older message and Down on the last a newer one. In shorter messages they go to older and newer messages at once. 2: any message of more than one line. 0: only a message long enough to have the whole window (more than three fifths of it), where they always do. |
| `COMMANDS_FIRST_PARAGRAPH` | `True` | COMMANDS_FIRST_PARAGRAPH: in a message of several lines, commands count only in the first one, by the same rules as in a single line; everything after it is part of the message (a picture counts anywhere). A later line that starts with a command asks first (COMMAND_LATER_ASK). False: no such rule. |
| `COMMAND_LISTS_IN_TURN` | `True` | COMMAND_LISTS_IN_TURN: several commands pasted or typed together, one on each line and nothing else, run one after the other. False: only the first counts, as in any other message. |
| `LOOKUP_FULL_COMMANDS` | `True` | LOOKUP_FULL_COMMANDS: whole Wikipedia articles. /lookup-full-search "Title" ["Title 2" ...] [question] is /lookup-search adding each article whole (f in a /lookup-search menu chooses the highlighted one whole); /lookup-full is /lookup adding its articles whole (not recommended: up to WIKI_MAX_ARTICLES of them). An article longer than one message may be (MAX_MESSAGE_CHARS_FOR_OLLAMA, or less on a small context) goes in as consecutive parts; articles that wouldn't fit in the context window beside what the conversation always keeps are refused, with their sizes. Both can be anywhere in a line, with each other and with the other commands. False: no such commands. |
| `LOOKUP_FULL_SEARCH_FLAG` | `"/lookup-full-search"` | The name of the /lookup-full-search command. |
| `LOOKUP_FULL_FLAG` | `"/lookup-full"` | The name of the /lookup-full command. |
| `SONGLOAD_MENU_ANYWHERE` | `True` | SONGLOAD_MENU_ANYWHERE (with LOAD_COMMANDS_ANYWHERE): /songload "" later in a line opens the song menu on the input line, as it does at the start of one (in the order written with a /silentvideoload ""). False: only at the start of a line; later in it, "No export .txt found for ''". |
| `MEMORY_NOTE_KEEPS_START` | `True` | MEMORY_NOTE_KEEPS_START (with PERSONA_MEMORIES): renaming the saved persona you are talking to keeps its conversation's start, so the memory note made again under the new name doesn't bring back memories saved during this conversation as earlier ones. False: the note made again can bring them back as earlier memories. |
| `SONGLOAD_MENU_AFTER_VIDEO_ONCE` | `True` | SONGLOAD_MENU_AFTER_VIDEO_ONCE (with SONGLOAD_MENU_ANYWHERE): a /songload "" straight after the opening /silentvideoload commands is left to their own song menu, so cancelling it doesn't open it a second time (and with LOAD_PICKER_AFTER_VIDEOLOAD = False it stays shut). False: cancelling it can open it a second time. |
| `SONGLOAD_LATER_MENUS_IN_TURN` | `True` | SONGLOAD_LATER_MENUS_IN_TURN (with SONGLOAD_MENU_ANYWHERE): several /songload "" later in a line open their menus one after another (stopping at a cancelled one), not one each time the draft is sent. False: one each time the draft is sent. |
| `EXIT_SLASH_COMMAND` | `True` | EXIT_SLASH_COMMAND: Musiclyse is left with /exit or /quit, typed on its own. Plain exit or quit on its own only says so (nothing is sent), so an "exit" meant for Musiclyse that reaches the shell after Musiclyse has already gone doesn't close the Terminal window; /exit or /quit with more text after it does nothing but say they work on their own. /help and the chat's how-to notes name them. False: Musiclyse is left with exit or quit. |
| `EXIT_FLAG` | `"/exit"` | The name of the /exit command. |
| `QUIT_FLAG` | `"/quit"` | The name of the /quit command. |
| `PROMPT_INPUT_SAFEGUARD` | `True` | PROMPT_INPUT_SAFEGUARD: the prompts no longer end Musiclyse by themselves when the terminal has been left in the wrong mode or set non-blocking by another program (every read then ends at once, which looked like the terminal going away): the non-blocking flag is taken off before each prompt, and a burst of "end of input" puts the terminal back as it was at the first prompt, once, and keeps waiting. A terminal that has really gone still ends it. False: a burst of "end of input" ends Musiclyse. |
| `DRAFT_EDITOR_HISTORY` | `True` | DRAFT_EDITOR_HISTORY: where Musiclyse edits a line put back on the prompt itself (with libedit, as on macOS: after /undo, a menu, /songfind, /similar, /play or Ctrl-C), Up and Down step through the earlier lines, as at the normal prompt, and a line sent from it goes into that history. False: Up and Down don't step through the history there. |
| `SIMILARITY_DEFAULT_PERSONA_ONLY` | `True` | SIMILARITY_DEFAULT_PERSONA_ONLY: while a custom or game persona is on, a comparison export's audio-similarity lines (the "Overall sonic similarity" paragraph and its scores) aren't sent to the chat, so only the default chat can quote them; a persona can still say how alike the songs sound from everything else. The default chat gets them either way. False: personas get those lines too. |
| `MEMORY_STATUS_COMMAND` | `True` | MEMORY_STATUS_COMMAND: /memory status says whether memories are on for the default persona or for the saved persona in use ("Memories for <name> are currently turned on."). False: it lists the /memory commands, as for any mistyped one. |
| `MEMORY_CHECK_COMMAND` | `True` | MEMORY_CHECK_COMMAND: /memory check opens a list of the default persona and every saved persona with its memory setting and how many memories it has; Enter turns the highlighted one's memories on or off (saved at once; no memory is made). False: /memory check asks for a memory about "check". |
| `MEMORY_TOGGLE_NEEDS_OWNER` | `True` | MEMORY_TOGGLE_NEEDS_OWNER: in a game, or with a custom persona that has no memories of its own (unsaved), /memory on, off and status say why, as saving a memory there does. False: on and off change the default persona's setting without saying so. |
| `PERSONA_MENUS_ALPHABETICAL` | `True` | PERSONA_MENUS_ALPHABETICAL: /personaload and /memory check list saved personas A to Z (letter case and accents ignored); the saves file keeps its own order. False: the order they were saved in. |
| `HELP_CATCH_UP` | `True` | HELP_CATCH_UP: /help (and the start-up list) also name what had no line there: /play's start-end form, --stills on a video load, /songload and /audioload later in a line, and the keys. False: they aren't named. |
| `CHAT_HOWTO_CATCH_UP` | `True` | CHAT_HOWTO_CATCH_UP: the default chat's how-to notes (only those; its voice and everything else in its system prompt are unchanged, and custom personas and games never get these notes) also name: --cover/--photo, /songreanalyse by name, the batch folder, --combine, /songload "", loads later in a line, video tools by name, what a chat save holds, persona reply labels and long descriptions, the Up/Down history and Ctrl-C at the prompt. False: the notes don't name them. |
| `PROMPT_FILL_SHORT_OF_EDGE` | `True` | PROMPT_FILL_SHORT_OF_EDGE (with PROMPT_STARTS_FRESH_LINE): the spaces written before each "You:" prompt stop one short of the window's right edge. Filling the line to the very edge made macOS Terminal treat it as running on into the next line, so after the window was widened, the text that followed a prompt (the next line of output, or the shell's prompt after /exit) was pulled up beside it. False: the spaces reach the very edge. |
| `HELP_LAYOUT_TIDY` | `True` | HELP_LAYOUT_TIDY (with HELP_FIT_WINDOW): the command list (at start-up and with /help) laid out for the window: the descriptions' column is set from the commands' lengths and the window's width, so most commands sit beside their description and only the longest go on a line of their own; descriptions wrap at no more than 88 characters, so a wide window keeps them readable; the notes between commands come after a blank line; in a window too narrow for that, every description goes under its command. The words are unchanged. False: the layout HELP_FIT_WINDOW gives on its own. |
| `HELP_BLANK_BETWEEN_ENTRIES` | `True` | HELP_BLANK_BETWEEN_ENTRIES (with HELP_LAYOUT_TIDY): a blank line between every command (and note) in the command list. False: no blank lines between the commands. |
| `HELP_TWO_LINES_BEFORE_SECTIONS` | `True` | HELP_TWO_LINES_BEFORE_SECTIONS (with HELP_SECTION_GAPS): two blank lines, not one, before each section heading of the command list after the first. False: one blank line. |
| `HELP_DESCRIPTIONS_CAPITALISED` | `True` | HELP_DESCRIPTIONS_CAPITALISED (with HELP_LAYOUT_TIDY): each command's description in the command list starts with a capital letter ("Analyse one track ..."); one that starts with a command (/silentvideoanalyse ...) is left as it is. False: the descriptions as written, most starting with a small letter. |
| `PERSONA_NAME_NOT_DEFAULT` | `True` | PERSONA_NAME_NOT_DEFAULT: /personasave and renaming in /personaload refuse the name "Default persona" (letter case and extra spaces ignored), the built-in persona's name in /memory check and /memory status; a persona already saved under it still loads. False: that name is accepted. |
| `MEMORY_STATUS_UNREADABLE_ERROR` | `True` | MEMORY_STATUS_UNREADABLE_ERROR: when the memory file of the default persona or of the saved persona in use can't be read, /memory status says so (no memories come in until it's fixed or removed) rather than "currently turned on". False: it says "currently turned on", as for a missing file. |
| `PERSONA_EMPTY_QUOTES_MENU` | `True` | PERSONA_EMPTY_QUOTES_MENU (with PERSONA_SAVE_COMMANDS): /persona "" (or '', or curly quotes) opens the saved personas, as /personaload does, rather than setting a persona whose description is the two quote marks. False: it sets a persona whose description is the two quote marks. |
| `PERSONASAVE_NAME_ARGUMENT` | `True` | PERSONASAVE_NAME_ARGUMENT: /personasave "Captain" saves the current persona under the name Captain straight away (without the quote marks; the usual name rules and the replace question still apply; /personasave "" asks for a name). False: it says to use /personasave on its own. |
| `PERSONA_NAME_QUOTES_DROPPED` | `True` | PERSONA_NAME_QUOTES_DROPPED: a name typed at /personasave's question, or when renaming in /personaload, loses one pair of quote marks around it ("Captain" is saved as Captain). False: kept as typed. |
| `CHAT_HOWTO_EXPORT_INSIDE` | `True` | CHAT_HOWTO_EXPORT_INSIDE: the default chat's how-to notes describe exporting with /songexport only, and /help's /songexport line no longer says "as the exporter script does" -- running the export script outside Musiclyse isn't suggested. Nothing else in the default chat's system prompt changes. False: the notes also mention running the exporter script, and /help's line says "as the exporter script does". |
| `CHAT_WIKI_LOOKUP_DEBUG` | `False` | True: Wikipedia lookups in the chat print their diagnostic notes (for troubleshooting). |
| `UNDO_COMMAND` | `True` | /undo removes the last thing you sent and everything it added to the conversation: your message and its images, the reply, and songs, Wikipedia articles and videos loaded with it. Repeat it to go further back, up to the last /clear, /clearall, /chatload, persona or game change. False: there is no /undo command. |
| `UNDO_FLAG` | `"/undo"` | The name of the /undo command. |
| `UNDO_REDRAWS_SCREEN` | `True` | After /undo the window is cleared and the conversation is shown again without the removed part, start-up text included (not during games). False: the window is left as it is. |
| `UNDO_FIRST_WARNING` | `True` | The /undo redraw (UNDO_REDRAWS_SCREEN) clears the whole Terminal window, the lines from before Musiclyse started included (the commands that launched it and anything earlier), and those can't be put back. So the first /undo of each session that would redraw (in a terminal, not in a game, with something to undo) says so and waits for one key: Y or Return goes ahead, N or Esc goes back with nothing undone. Once confirmed it isn't asked again until Musiclyse is started again (persona changes, games, /clear and /clearall don't bring it back). False: no question. |
| `UNDO_WARNING_SHORT` | `True` | That question in its short form, on one line ("/undo will delete everything in the terminal window from before the start of this Musiclyse session, ..."), with no "yes" or "no" printed after the key. False: a longer wording. |
| `UNDO_RESTORES_MESSAGE` | `True` | After /undo the removed message is put back on the input line to edit or send again. False: the input line starts empty. |
| `CHAT_MODEL_KNOWLEDGE_CUTOFF` | `{"gemma4": "January 2025"}` | When each chat model's own knowledge stops, by part of the model's name (matched as in CHAT_NUM_CTX_BY_MODEL). A model not listed is told only that it stops some time before today. |
| `CHAT_IMAGES_FILL_CONTEXT` | `True` | The chat sends every image in the conversation as long as the conversation fits the model's context window (each counted as CHAT_IMAGE_TOKENS), instead of only the newest MAX_WRITER_IMAGES_PER_TURN. When it no longer fits, its oldest quarter goes in one go (CHAT_TRIM_HISTORY), images included. Scans keep MAX_WRITER_IMAGES_PER_TURN. False: past MAX_WRITER_IMAGES_PER_TURN images the oldest is left out of each request, so the model re-reads the conversation from there with every new image. |
| `CHAT_IMAGE_TOKENS_BY_SIZE` | `True` | Each image in the chat is counted as what it really costs, from its size (a 768x432 video still about 146 tokens, a large picture at most about 486 with gemma4 on Ollama 0.40), instead of CHAT_IMAGE_TOKENS for every image; the context figures and what fits in the conversation follow. The rule's numbers are in the development settings. With CHAT_IMAGE_TOKENS_CALIBRATE the costs are also measured once whenever Ollama or the chat model changes (a short pause before the first chat message, with a note), and the measured costs are used if Ollama no longer follows the rule. CHAT_IMAGE_TOKENS_BY_SIZE False: every image counted as CHAT_IMAGE_TOKENS. CHAT_IMAGE_TOKENS_CALIBRATE False: only the rule, never measured. |
| `CHAT_IMAGE_TOKENS_CALIBRATE` | `True` | Each image in the chat is counted as what it really costs, from its size (a 768x432 video still about 146 tokens, a large picture at most about 486 with gemma4 on Ollama 0.40), instead of CHAT_IMAGE_TOKENS for every image; the context figures and what fits in the conversation follow. The rule's numbers are in the development settings. With CHAT_IMAGE_TOKENS_CALIBRATE the costs are also measured once whenever Ollama or the chat model changes (a short pause before the first chat message, with a note), and the measured costs are used if Ollama no longer follows the rule. CHAT_IMAGE_TOKENS_BY_SIZE False: every image counted as CHAT_IMAGE_TOKENS. CHAT_IMAGE_TOKENS_CALIBRATE False: only the rule, never measured. |
| `CHAT_MAX_IMAGES_PER_MESSAGE` | `None` | The most images one chat message can attach (pictures and video frames together) with CHAT_IMAGES_FILL_CONTEXT; None: as many as fit. With CHAT_IMAGES_FILL_CONTEXT False, MAX_WRITER_IMAGES_PER_TURN applies instead. |
| `GIF_FRAMES_IN_CHAT` | `True` | The default chat and custom personas only (games, /image-persona and a picture waiting to become a persona are unchanged): an animated GIF sent with a chat message goes as its pictures, not as one picture (the chat model reads only a GIF's first frame) -- every different picture up to GIF_CHAT_MAX_FRAMES, at steady intervals through it beyond that, a frame repeated without change once -- and the message's private note gives its size, frames, length, frame rate and looping, and when each picture appears and how long it stays, so the reply follows its pace. A message that is only GIFs is sent as one. The pictures and the note are saved with the conversation. A GIF with one frame, or over 3,000 frames (the user is told), is sent as before. False: a GIF is sent as one picture. |
| `GIF_FPS_OPTION` | `True` | --gif-fps N sets an animated GIF's frame rate in place of its own timing (0: its own timing again): after a GIF's path in a chat message (with GIF_FRAMES_IN_CHAT); on /silentvideoanalyse, where it re-times an analysis made already, with nothing analysed again, and stays with it until another is given; and on a /silentvideoload line, where it re-times before loading -- a GIF loaded in the conversation already gets its new timing in a new message at the end, earlier messages unchanged (both with VIDEO_GIF_FRAMES). Not in a batch, and not with /musicvideoanalyse or /audiovideoanalyse. False: there is no such option. |
| `GIF_CHECK_FPS` | `True` | --check-fps shows a file's frame rate, and nothing else is done: after a picture's or video's path in a chat message (outside games and a pending image persona), nothing is sent or added to the conversation; on /silentvideoanalyse, /musicvideoanalyse and /audiovideoanalyse, nothing is analysed. An animated GIF: its frames, length, frame rate, shortest and longest frame times and looping; a still picture: that it isn't animated; an animated WebP, PNG or AVIF: that only animated GIFs are supported for now; a video: its average and nominal frame rates, length and frames. False: the option isn't taken. |
| `VIDEO_GIF_FRAMES` | `True` | /silentvideoanalyse and /silentvideobatch analyse an animated GIF frame by frame instead of a still a second -- every different picture up to VIDEO_GIF_MAX_FRAMES, at steady intervals through it beyond that, at its own timing or --gif-fps's -- and its loaded text says it is an animated GIF and how long each picture stays. A GIF analysed before as a video keeps that analysis, and this one is made beside it. A batch skips GIFs that aren't animated. False: a GIF given to /silentvideoanalyse is sampled a still a second, and a batch leaves GIFs out. |
| `GIF_CHAT_MAX_FRAMES` | `32` | The most pictures of an animated GIF one chat message sends: every different picture up to this many, at steady intervals through it beyond that (a frame repeated without change counts once). Each is up to about 300 tokens. Under CHAT_MAX_IMAGES_PER_MESSAGE (or MAX_WRITER_IMAGES_PER_TURN), a GIF has the room that limit leaves. |
| `VIDEO_GIF_MAX_FRAMES` | `64` | The most pictures of an animated GIF /silentvideoanalyse analyses: every different picture up to this many, at steady intervals through it beyond that. A new number makes a new analysis of a GIF analysed before. |
| `UNDO_FRESH_READ` | `False` | After /undo, Ollama unloads the chat model, so the next reply loads it again and reads the whole conversation from scratch instead of going back to a saved point. Slower; for when replies straight after /undo seem confused. False: Ollama carries on from its saved point. |
| `CHAT_EXPORTS_MAX_SHARE` | `0.85` | How much of the chat's prompt space (the context window less the reply's share) the loaded exports may fill together, leaving the rest for the conversation; less 2,000 tokens for the labels and notes that go with them. An export that doesn't fit whole keeps everything a --level plus export has, plus as many of the extra detail sections of --level high and full as fit, shared fairly between the loaded exports; the chat model is told which sections were left out. Loading another export can change what the others keep. None: exports are always sent whole, and the oldest is left out of each request when they don't fit. |
| `CHAT_LOAD_SHOWS_FIT` | `True` | Loading an export says whether each one fits whole in the chat's context window and how much of the room for exports the loaded ones use; and after a reply, a note when part of the loaded exports had to be left out of that request. False: no such lines. |
| `CHAT_MEMORY` | `True` | Memories. MEMORY_FLAG on its own asks the chat model for a short memory of the conversation (with a topic after it, of that one thing) and shows it on a screen: Enter saves it, e edits it, Esc cancels. "MEMORY_FLAG list" shows them (Enter reads one, d deletes one); "MEMORY_FLAG off" / "on" stop or restart bringing them into conversations (remembered between sessions). In the default chat (and, with PERSONA_MEMORIES, each saved custom persona; never games), each new conversation gets the saved memories as one note after the system prompt -- memories saved with a loaded track first, then the newest -- up to CHAT_MEMORY_MAX_TOKENS; a track loaded later adds its own memories that weren't in that note. The default chat's how-to notes mention the command. False: no memories and no /memory command. |
| `CHAT_MEMORY_FILE` | `""` | "" = memories.json beside this script |
| `CHAT_MEMORY_MAX_TOKENS` | `4000` | The most room the memory note takes, in tokens (2,000 holds about 20 memories of 60 words; 4,000 about 45). CHAT_MEMORY_MAX_SHARE limits it on small windows. 2000 before 0.9.2. |
| `CHAT_MEMORY_MAX_SHARE` | `0.04` | The most of the chat's context window the memory note may take (0.04: 4%), which matters on small windows: the smaller of this and CHAT_MEMORY_MAX_TOKENS counts, but a limit above 2,000 is never brought below 2,000. None: no share, only the number. |
| `CHAT_MEMORY_FULL_NOTICE` | `True` | When some saved memories don't fit in that room, a line says how many were left out as the conversation starts (once for the same numbers). False: they are left out without a word. |
| `MEMORY_FLAG` | `"/memory"` | Memories. MEMORY_FLAG on its own asks the chat model for a short memory of the conversation (with a topic after it, of that one thing) and shows it on a screen: Enter saves it, e edits it, Esc cancels. "MEMORY_FLAG list" shows them (Enter reads one, d deletes one); "MEMORY_FLAG off" / "on" stop or restart bringing them into conversations (remembered between sessions). In the default chat (and, with PERSONA_MEMORIES, each saved custom persona; never games), each new conversation gets the saved memories as one note after the system prompt -- memories saved with a loaded track first, then the newest -- up to CHAT_MEMORY_MAX_TOKENS; a track loaded later adds its own memories that weren't in that note. The default chat's how-to notes mention the command. False: no memories and no /memory command. |
| `MEMORY_COMMAND_GUARD` | `True` | /memory followed only by command words (list, on, off and the like, but not exactly list, on or off -- "/memory list off", say) is taken as a mistyped command: it lists the three /memory commands instead of saving a memory about those words. False: they're the memory's topic. |
| `CHAT_PERSONA_SPEAKER` | `"Musiclyse (custom persona)"` | The name in front of each chat reply while a custom persona is on (one set with PERSONA_FLAG, with or without an /image-persona picture, or one brought back with a saved chat), so its replies aren't taken for the default assistant's. The default chat and games keep their own names. Only the screen changes: nothing is sent to the chat model differently. With PERSONA_LABEL_NAMES on, the label names the saved persona instead ("Musiclyse (name)", or "Musiclyse (unsaved custom persona)"). False or "": "Musiclyse", as in the default chat (and PERSONA_LABEL_NAMES has no effect). |

### Wikipedia lookup

| Variable | Default | Description |
|---|---|---|
| `ENABLE_WIKI_CONTEXT` | `True` | Use the local Wikipedia database for /lookup and the other lookups. False: the database isn't used. |
| `WIKI_DB_PATH` | `"music_wiki_heavy.db"` | The Wikipedia database file. A name or relative path is in the folder Musiclyse is started from; a full path works anywhere, and ~ stands for your home folder. |
| `WIKI_DB_TIMEOUT_S` | `5.0` | Seconds to wait when the database is busy |
| `WIKI_STARTUP_NOTE` | `True` | At start-up, one line above the first prompt names the Wikipedia database in use, or a warning says that there is none at WIKI_DB_PATH (or that it can't be used) and what that affects. Musiclyse works without one. False: neither. |
| `ARTIST_CARDS` | `True` | When a message to the default chat names a musician, a band or an actor, a short background card about them (who they are, members, studio albums with their years) from the database goes with that message by itself, and a line says so. Each artist once in a conversation (again if the card was among the oldest messages and those were left out), and not when their article is already there from /lookup or a loaded export. A name that is also an ordinary word needs a sign in the message that the artist is meant. Never in games or with custom personas. Without a database, no cards. False: no cards. |
| `ARTIST_CARDS_PER_MESSAGE` | `2` | How many new artists' cards one message can bring, at most. |
| `ARTIST_CARD_SONGS` | `True` | When a message asks for songs by an artist with a card (which are the best, a few to start with; also an actor who has made records), their titles from the same database go with it too, and a line says so: the songs that have an article, and the track listings of their records as first issued. Each artist's once in a conversation. False: no song lists. |
| `ARTIST_CARD_KNOWN_SONGS` | `True` | Every card of somebody who has made records names some of their songs, the best-known ones first (titles and years only), and the chat takes the songs it names from there, so that it doesn't make up or mix up a hit. False: cards without songs. |
| `ARTIST_CARD_FILMS` | `True` | When a message asks about the films or the television of an actor with a card (what they have been in, which are the best; also a musician who has acted), the titles from the same database go with it too, and a line says so: from the tables in their article or in one of its own, films and television apart, with the years. Each person's once in a conversation. False: no film lists. |
| `ARTIST_CARD_WITH_SONGS` | `True` | When a song is loaded into the default chat without Wikipedia background, a card about its artist goes with your first question after it, if the database shows which artist it is: names, years and titles only, with nothing about style, instruments or sound, so that how the song is described still comes from the song alone. A line says so. The comment on a song that is loaded without a question is as it was. False: only when a message names the artist. |
| `WIKI_CONTEXT_MAX_CHARS_PER_ARTICLE` | `1800` | Per-article cap — enough for lead + a track listing or reception section |
| `WIKI_CONTEXT_TOTAL_MAX_CHARS` | `5000` | Hard ceiling on the WHOLE block regardless of article count |
| `WIKI_WORD_FORMS` | `True` | When /lookup or /lookup-search comes with a question, the paragraphs chosen inside each article also match other forms of the question's words ("die" also finds "died", "death" and "dead"; "record" finds "recorded" and "recording"). Which articles are found, and how much of each is sent, are the same. False: only the question's words as written. |
| `LOOKUP_NO_REPEATS` | `True` | /lookup and /lookup-search never send again text that is already in this conversation (from an earlier lookup or a loaded export). A paragraph sent cut short before (or the article's opening, cut short and then chosen in full) adds only the part not yet sent, starting with "...", and the room this saves goes to new paragraphs. Which articles are found, and the length limits, are the same. False: text already in the conversation can be sent again. |
| `WIKI_MAX_ARTICLES` | `6` | E.g. song article + album article + artist article, combined |
| `WIKI_DELETE_COMMAND` | `False` | /wikidelete: mark Wikipedia articles (also with d in /lookup-search menus) and make a clean copy of the database without them. False (the default): no /wikidelete command, and no d in /lookup-search menus. |
| `WIKI_DELETE_LIST` | `""` | The list of marked titles; "" = "<database>-deletions.txt" beside it |
| `LOOKUP_SEARCH_COMMAND` | `True` | /lookup-search "Title" ["Title 2" ...] [question]: Wikipedia articles chosen by title; a phrase in several titles opens a menu. False: no /lookup-search command. |
| `LOOKUP_SEARCH_MENU_MAX` | `0` | Titles listed in one /lookup-search menu; 0 = all |

### File tags, saving, batch and export

| Variable | Default | Description |
|---|---|---|
| `ENABLE_FILE_METADATA` | `True` | Read an audio file's tags (title, artist, album and the like) and embedded artwork when it is analysed. False: they aren't read. |
| `SONG_LYRICS_TAG_WARNING` | `True` | Before /songanalyse or /songreanalyse scans a song audio file (not a video) whose tags hold no usable lyrics (judged as the scan judges them; /songanalyse only when the file isn't already saved), it says that adding them first, with a tool such as LyricsFinder, usually makes the scan quicker and its timestamps and section labels more accurate (an instrumental has none to add), and waits for one key: Y or Return scans, N or Esc cancels. Without a keyboard to answer (input not from a terminal) the warning is printed and the scan goes ahead. Needs ENABLE_FILE_METADATA. False: no warning. |
| `SONG_BATCH_LYRICS_TAG_WARNING` | `True` | The same for /songbatch, once at the start: the song audio files in the folder that will be scanned (not already saved) and have no usable lyrics in their tags are listed, and one key starts the batch or cancels it. False: no warning. |
| `BATCH_PAUSE_BETWEEN_TRACKS_S` | `20.0` | Seconds to wait between batch tracks, so macOS can reclaim memory before the next one. |
| `BATCH_RETRY_CRASHED_ANALYSIS` | `True` | Retry a track once when its analysis process crashes. False: a crashed track is reported as failed. |
| `BATCH_TRACK_TIMEOUT_S` | `None` | Optional time limit, in seconds, for each stage of one /songbatch track (each runs in its own process). None (default) = no limit. When set, a stage still running at the limit is stopped and the track is reported as failed, so one stuck track cannot stall an overnight batch. Leave generous room for long tracks and for the first run, which loads the listening model from disk. |
| `BATCH_ISOLATE_PER_TRACK` | `True` | Each track is analysed in a fresh process, so memory can't build up from track to track. False: every track in Musiclyse's own process. |
| `BATCH_SPLIT_IDENTITY_PROCESS` | `True` | (with BATCH_ISOLATE_PER_TRACK) each track runs as two processes: the heavy analysis, then a fresh one that works out the singer and saves. False: one process per track. |
| `BATCH_LOG_RSS` | `True` | The process's memory use is printed after each track's clean-up. |
| `BATCH_UNLOAD_OLLAMA` | `True` | The chat model is unloaded from Ollama whenever a batch doesn't need it. |
| `BATCH_OLLAMA_KEEP_ALIVE` | `0` | How long Ollama keeps the chat model after a batch's short requests (cover art, singer identity); 0 unloads it at once. |
| `BATCH_PRE_IDENTITY_SETTLE_S` | `5.0` | Seconds to wait, after the analysis models are unloaded, before the chat model is loaded to work out the singer. |
| `BATCH_DEFAULT_FOLDER` | `"songbatch"` | A bare /songbatch (no folder given) analyses the folder with this name beside the script, when there is one; an absolute path works too. "": a bare /songbatch only shows how to use it. "songbatch", for /songbatch (0.8: "batch"). |
| `SONG_BATCH_OLD_FOLDER` | `"batch"` | A bare /songbatch when there is no BATCH_DEFAULT_FOLDER folder beside the script, but one with this name (the folder 0.8 used), analyses that one and says so. "" turns this off. |
| `EXPORT_COMMAND` | `True` | /songexport runs the exporter script beside this one (musiclyse-0.9.2-export.py, which can also be run outside Musiclyse) with the same arguments it takes there; no file or folder means the saves in saved-songs/, and empty quotes choose songs from a menu. False: no /songexport command. |
| `EXPORT_WIKI_DB_FROM_SETTINGS` | `True` | When /songexport adds Wikipedia background (with --wiki, or by default if the exporter's settings say so) and you don't give --wiki-db yourself, it uses the database in WIKI_DB_PATH, as the chat does (when that file exists). The exporter itself is unchanged. False: the exporter's own default, music_wiki_heavy.db beside it. |
| `BATCH_STALL_RETRY` | `True` | /songbatch: a track whose listening model produces nothing for BATCH_STALL_MINUTES is stopped and analysed again once (it had hung; results are not affected). False: no such check. |
| `BATCH_STALL_MINUTES` | `10.0` | /songbatch: a track whose listening model produces nothing for BATCH_STALL_MINUTES is stopped and analysed again once (it had hung; results are not affected). False: no such check. |
| `SAVE_DIR` | `os.path.join(".", "saved-songs")` | Song analyses are saved here |
| `EXPORT_SEARCH_DIR` | `os.path.join(SAVE_DIR, "llm-ready")` | /songload looks for export .txt files here and in every folder inside it (the export script writes to saved-songs/llm-ready/<level>-... by default). A full path to a .txt anywhere also works. |

### Speed, memory, model loading and debugging

| Variable | Default | Description |
|---|---|---|
| `UNLOAD_OMNIZART_AFTER_STEM_MIDI` | `True` | Free Omnizart's models after the stems are transcribed (False: kept loaded) |
| `FAST_MODE` | `False` | Safe speedup: skip self-check pass (one fewer listening-model generation) |
| `DEEP_MODE` | `False` | If True: larger token budgets and two extra analysis categories — more |
| `DEBUG_MODEL_LOADING` | `False` | True to show raw model-loading log lines instead of a status line |
| `DEBUG_STEM_MIDI` | `False` | True = verbose per-stem note-count debugging |
| `PARALLEL_ANALYSIS` | `True` | Run independent work at the same time instead of one step after another: * signal processing (analysis WAV, objective/beat report, Essentia, PANNs genre/mood, the section map's beat grid and features) and Demucs + the vocal pitch report run in the background while the listening model does its era and main passes on the GPU; * Omnizart transcribes the separated stems in a separate process as soon as Demucs finishes, while the listening model and Whisper keep working (a process rather than a thread: TensorFlow, spleeter and fork-based multiprocessing are not safe to mix with a GPU job in the same process); * the per-stem instrument-tagger windows and the CLAP embedding are computed in the background as well. Every piece runs the same code on the same input as in order and is used exactly as the in-order run would have used it; anything that fails in the background is simply redone in order. This changes the speed only; the results are the same. False: every step runs one after another. |

### Listening model (MOSS-Music)

| Variable | Default | Description |
|---|---|---|
| `MOSS_MODEL_ID` | `"OpenMOSS-Team/MOSS-Music-8B-Instruct"` | The listening model: MOSS-Music-8B-Instruct (OpenMOSS, Apache-2.0; Qwen3-8B language model + MOSS audio encoder, ~9.1B parameters, ~18 GB in bf16). Weights and tokenizer come from Hugging Face; the model code comes from a clone of OpenMOSS's GitHub repo (see MOSS_MUSIC_CODE_DIR). |
| `MOSS_MODEL_REVISION` | `None` | Optional: a commit hash from the model's Hugging Face page, to pin the exact weights you have tested (None = latest). |
| `MOSS_MUSIC_CODE_DIR` | `None` | Folder of your clone of https://github.com/OpenMOSS/MOSS-Music (the folder that contains src/modeling_moss_music.py). None = look in the MOSS_MUSIC_CODE_DIR environment variable, then a "MOSS-Music" folder next to this script, then ~/MOSS-Music. Tested at commit ad107c7d (May 2026). |
| `MOSS_TORCH_DTYPE` | `torch.bfloat16` | The number format the listening model runs in |
| `MOSS_SHOW_PROGRESS` | `True` | Show live progress on the status line while MOSS-Music is generating: how long it took to read the audio and prompt, then tokens written and speed, e.g. "Listening — estimating era... (read in 41s · 96/1024 tokens · 6.2/s)". Display only; replies are unaffected. |

### Lyrics transcription (Whisper) and tag lyrics

| Variable | Default | Description |
|---|---|---|
| `WHISPER_PROGRESS` | `True` | WHISPER_PROGRESS: the Whisper stage shows each decoding pass as it runs ("Whisper pass 2: cross-check (sampled)...") and, after loading, after each pass and after unloading, a memory readout: this process, the Apple GPU memory PyTorch has in use and holds cached, the Omnizart helper process when it is running, and the Mac's free memory. Display only -- nothing it prints feeds the analysis. False: no pass names or memory readouts. |
| `WHISPER_MODEL_ID` | `"openai/whisper-large-v3"` | The Whisper model that transcribes the lyrics |
| `WHISPER_TORCH_DTYPE` | `torch.float16` | The number format Whisper runs in |
| `WHISPER_LANGUAGE` | `""` | With WHISPER_HOLD_LANGUAGE, a language code ("en", "fr", "de" ...) to use for every track instead of deciding per track; "" decides per track. |

### SongFormer

| Variable | Default | Description |
|---|---|---|
| `SONGFORMER_COMMAND` | `True` | SongFormer: the SongFormer helper beside this script (musiclyse-0.9.2-songformer.py) runs in SongFormer's own Python. Analyses run it to check their section maps (see SONGFORMER_CORRECT_STRUCTURE below); /songformer (SONGFORMER_SLASH_COMMAND) runs it on its own, writing only saved-songs/songformer/ and comparison reports. False: SongFormer isn't used at all. |
| `SONGFORMER_PYTHON` | `""` | SongFormer's own Python; "" = ~/SongFormer/env/bin/python (install_songformer.sh) |
| `SONGFORMER_REPO` | `""` | SongFormer's code folder; "" = SongFormer beside this script, else ~/SongFormer/code |
| `SONGFORMER_DEVICE` | `"auto"` | Auto (the Mac GPU when it works, else the CPU), mps or cpu |
| `SONGFORMER_AFTER_ANALYSIS` | `False` | True: /songanalyse, /songreanalyse, /songbatch and /musicvideoanalyse then scan new saves with SongFormer |
| `SONGFORMER_SLASH_COMMAND` | `False` | /songformer itself (setup, selftest, scan, compare, check). False hides the command and its line in the command list, while analyses still use SongFormer as SONGFORMER_COMMAND and SONGFORMER_CORRECT_STRUCTURE say. |
| `SONGFORMER_CORRECT_STRUCTURE` | `True` | Master switch (False: every rule below is off). While a song is analysed, SongFormer's sections check and correct Musiclyse's own section map. Musiclyse's map is always built first, as before; SongFormer may then only (1) move a boundary both of them found onto SongFormer's more precise time, (2) add a missed section change that Musiclyse's own evidence also supports, (3) vote on section names below song tag headers and the title line, and (4) name an instrumental's opening and closing parts when both agree. No SongFormer set up, or a failed scan: Musiclyse's own map is used. Lyrics, lyric timing, vocalist identity, key and tempo are never changed. False: Musiclyse's own section map only. |
| `SONGFORMER_SCAN_TIMEOUT_S` | `600` | A scan taking longer is abandoned (Musiclyse's own map is kept) |
| `SONGFORMER_AUDIO_FOLDERS` | `[]` | Folders (and their subfolders) where /songformer scan looks for a song's audio when it is no longer where the song was analysed -- moved or renamed, recognised by its file name and by the size and modification time recorded in the save, as /songanalyse and /songbatch recognise a moved file. /songformer scan --audio-folder "<folder>" adds one for that run. Saves are never changed. Example: SONGFORMER_AUDIO_FOLDERS = ["~/Music/Musiclyse"]. Empty: only where it was analysed. |

### Stems, notes and MIDI

| Variable | Default | Description |
|---|---|---|
| `DEMUCS_MODEL` | `"htdemucs_6s"` | The Demucs model that separates the stems |

### Genre, style and sound similarity

| Variable | Default | Description |
|---|---|---|
| `CLAP_MODEL_ID` | `"laion/larger_clap_music_and_speech"` | The CLAP model behind sound similarity |
| `CLAP_USE_MPS` | `False` | Save-time feature; avoid competing with Ollama on unified memory |
| `DISCOGS_STYLE_MODEL_ID` | `"mtg-upf/discogs-maest-30s-pw-73e-ts"` | ENABLE_DISCOGS_STYLES: a third, finer genre signal. MAEST, a music classifier trained on Discogs, names the record-shop styles the recording sounds like from 400 (Disco, Europop, Beat, Psychedelic Rock, Britpop, Glam, New Wave, ...). Shown as a DISCOGS STYLE SIGNAL block after the recommended genre and saved in the song's .json; it adds detail and does not change the recommended genre, the key/tempo decisions or any other result. Runs on the CPU during the background signal processing (a few seconds per song; about 0.5 GB while it runs, freed afterwards). Needs a one-time download (~350 MB): python musiclyse_style_setup.py. Until then it is skipped with a one-line note. Model licence: CC BY-NC-SA 4.0 (non-commercial), like Essentia's models. ENABLE_DISCOGS_STYLES is in the development settings; False there: no style signal. |

### Instruments and arrangement

| Variable | Default | Description |
|---|---|---|
| `ENABLE_JAMENDO_INSTRUMENTS` | `True` | MTG-JAMENDO INSTRUMENT TAGS: a second, independent instrument classifier (MTG's Discogs-EffNet + MTG-Jamendo instrument head, 40 classes, finer on electronic sounds), run on the full mix and the separated stems with onnxruntime on the CPU. Saved in the .json as "jamendo_instruments" only; it is NOT added to the analysis text, so the writer and every existing decision are unchanged. One-time download: python musiclyse_jamendo_setup.py (until then skipped with a one-line note). Licence CC BY-NC-SA 4.0 (non-commercial). False: no tagging and no such field; the rest of the scan and save is the same. |
| `JAMENDO_MODEL_DIR` | `""` | "" = ~/mtg_jamendo_data (shared by every install) |
| `JAMENDO_THREADS` | `4` | Onnxruntime CPU threads |

### Video

| Variable | Default | Description |
|---|---|---|
| `VIDEO_CHAT_MAX_TOKENS` | `64000` | Experimental visual-report input budget (estimated text tokens, before song context): a video whose report is longer doesn't load. 64000 from 0.9.1 (32000 before), for machines with at least 64 GB of memory. |
| `VIDEO_CHAT_AUTO_FRAMES` | `0` | 0–8 evenly spaced reference images per loaded video; zero keeps text-only loading. |
| `MUSICVIDEO_PAIR_FILE` | `"musicvideo-pair.json"` | In the video's folder: which song save it pairs with |
| `MUSICVIDEO_COMMANDS` | `True` | /musicvideoanalyse <video>: analyse the song (audio), then the pictures (video), from one music video file. /musicvideoload <name>: load the song's text export and the video together, already paired, with matching timings. False: no music video commands. |
| `MUSICVIDEO_EXPORT_LEVEL` | `"plus"` | The song export /musicvideoload and /hybridvideoload load, and the one /musicvideoanalyse, /hybridvideoanalyse and the loads make: a level (brief, standard, plus, high, full) and whether it has Wikipedia background. |
| `MUSICVIDEO_EXPORT_WIKI` | `False` | Goes with MUSICVIDEO_EXPORT_LEVEL (see its description). |
| `VIDEO_CHAT_KEY_FRAMES` | `6` | A loaded video also comes with up to this many of its frames for the chat model to see (0-8), picked from different shots, frames where someone is seen singing first, never black or blank ones. VIDEO_CHAT_AUTO_FRAMES above 0 takes its place (evenly spaced frames). 0: the video's report only, with no frames. |
| `STILLS_COMMAND` | `True` | /stills N sets how many stills the videos loaded after it come with, for this session (0 up to VIDEO_CHAT_MAX_STILLS; evenly spaced ones when VIDEO_CHAT_AUTO_FRAMES is set, else picked as above). /stills on its own says the number, /stills default goes back to the settings above. With videos already loaded, a higher number adds the stills each is missing, in one message at the end of the conversation (what is already there stays). Not in games. False: no /stills command. |
| `STILLS_FLAG` | `"/stills"` | The name of the /stills command. |
| `VIDEO_CHAT_MAX_STILLS` | `256` | /stills N sets how many stills the videos loaded after it come with, for this session (0 up to VIDEO_CHAT_MAX_STILLS; evenly spaced ones when VIDEO_CHAT_AUTO_FRAMES is set, else picked as above). /stills on its own says the number, /stills default goes back to the settings above. With videos already loaded, a higher number adds the stills each is missing, in one message at the end of the conversation (what is already there stays). Not in games. False: no /stills command. |
| `STILLS_LOAD_OPTION` | `True` | --stills N on a video load line (silent, music or audio videos) gives that load N stills (0 up to VIDEO_CHAT_MAX_STILLS), whatever /stills or the settings above say; the next loads go back to those. False: --stills is part of the line's question. |
| `STILLS_EXACT_TOTAL` | `True` | /stills N with videos already loaded tops each up to N stills in all (a spread of the ones it's missing), never past N. False: a video loaded with a different number can end up with more than N. |
| `STILLS_IN_GUIDE` | `True` | The chat model's guide to Musiclyse's commands also explains /stills (and --stills), so it can suggest them. Only that guide changes; the persona's wording doesn't. False: the guide doesn't mention them. |
| `AUDIOVIDEO_COMMANDS` | `True` | /audiovideoanalyse <video>: analyse the sound of a video that isn't a music video (speech, background music, other sounds, as /audioanalyse), then its pictures (as /silentvideoanalyse), from one file. /audiovideoload <name>: load the pictures and the sound's export together, already paired, with matching timings. /musicvideoload doesn't load a video paired this way, and /audiovideoload doesn't load a music video: each says which command does. Needs AUDIO_COMMANDS. False: no audio video commands, and /musicvideoload doesn't leave out videos paired with an audio save. |
| `AUDIOVIDEO_PAIR_FILE` | `"audiovideo-pair.json"` | In the video's folder: which audio save it pairs with |
| `HYBRIDVIDEO_COMMANDS` | `True` | Hybrid videos: a video whose sound has songs in some stretches and other sound (speech, other music, other sounds, quiet) in the rest. /hybridvideoanalyse "<video>" --music 0:45-3:58 ["Artist - Title"] [--snippet 5:10-5:40 ["Artist - Title"]] ... analyses the whole sound (as /audiovideoanalyse), the pictures (asking who is seen speaking or singing) and each named stretch as a song (from a lossless copy of the stretch kept in the video's folder, tagged with the song's artist and title when given); --snippet marks part of a song rather than the whole of it. Everything not named stays the sound's. It then exports the sound and the songs for the chat (the songs at MUSICVIDEO_EXPORT_LEVEL). /hybridvideoload <name> loads the pictures, the sound's export and each song's export together: the video's text lists the song parts and gives each song's time beside the video's inside them, and the notes pairing them give each song's sections in video time. Needs MUSICVIDEO_COMMANDS and AUDIOVIDEO_COMMANDS. False: no hybrid video commands, and every other command behaves as before. |
| `HYBRIDVIDEO_KEEPS_OTHER_KINDS` | `True` | A video that is also a music video or an audio video (its folder has a /musicvideoanalyse or /audiovideoanalyse note) stays loadable with /musicvideoload or /audiovideoload after a /hybridvideoanalyse of the same file, as well as with /hybridvideoload: each load goes by its own note. False: the newest note decides which of them loads it. |
| `VIDEO_SONG_NAME_OPTIONS` | `True` | --artist "Artist" --title "Title" name a video's song: on /musicvideoanalyse (the song is analysed and saved as "Artist - Title", with those tags, instead of what the file's own tags give; without --name the video takes that name too), and straight after each --music or --snippet part of /hybridvideoanalyse (one pair for each part). --title alone keeps the artist the file gives (none for a hybrid part); --artist needs --title. False: the two flags aren't taken. |
| `HYBRID_PART_IMAGES` | `True` | With SCAN_IMAGE_OPTIONS: --cover "image" and --photo "image" straight after a song part's times on /hybridvideoanalyse (one of each for each part), as on /musicvideoanalyse: that part's song is analysed with them, and again even when it is already saved. False: the part takes neither. |
| `HYBRIDVIDEO_PAIR_FILE` | `"hybridvideo-pair.json"` | In the video's folder: its sound, its song parts and their songs |
| `HYBRIDVIDEO_PARTS_FOLDER` | `"song-parts"` | In the video's folder: the lossless copies of its song parts |
| `MUSICVIDEO_AUTO_EXPORT` | `True` | /musicvideoanalyse exports the song for the chat when it finishes, and /musicvideoload exports it when its export is missing or older than its song's save, both at MUSICVIDEO_EXPORT_LEVEL. False: they say which export command to run instead, as before. |
| `VIDEO_EXPORT_LEVEL_OPTION` | `False` | --level brief\|standard\|plus\|high\|full on a /musicvideoanalyse, /musicvideoload, /hybridvideoanalyse or /hybridvideoload line sets the level of the song exports it makes and loads. Off by default, so music and hybrid video song exports are always at MUSICVIDEO_EXPORT_LEVEL ("plus"); --level stays for /songexport (standalone song exports). False: --level is part of the line's question. |
| `AUDIOVIDEO_REEXPORT_CHANGED` | `True` | /audiovideoload also writes the sound's export again when the export rules have changed since it was written (an export made now would read differently), not only when it is missing or older than the analysis. False: only when it is missing or older than the analysis. |
| `AUDIO_DRAFT_MENUS` | `True` | /audioload "" and /audiovideoload "" open their menu as the line is entered and put the choice into the line, to finish the question before sending -- as /songload "" does. False: the menu opens after the line is sent, and the line goes as it was typed. |
| `DRAFT_TRAILING_SPACE` | `True` | When a "" menu has put a name at the end of the line, a space follows it, so a question typed straight after doesn't run into the name (/musicvideoload and /silentvideoload read "name"what as one word and found no video). False: no space is added. |
| `LOAD_NAME_MENUS_RETURN` | `True` | When part of a name after a load command matches several items, choosing one from the menu puts its full name into the line, to finish the question before sending, as the "" menus do; Esc puts the line back as it was. False: the choice is loaded and the line sent at once. |
| `LOAD_NAME_MENUS_IN_TURN` | `True` | When several names on the line match several items each, their menus open one after the other, and the line comes back once with every choice in it. Esc keeps the choices already made. False: the line comes back after each menu. |
| `AUDIO_REANALYSE_BY_NAME` | `True` | /audioreanalyse also takes a saved recording's name (empty quotes: a menu), analysing it again from the original file its save records, or a folder, analysing every recording in it again (each in its own process, replacing their saves). A path to a recording works too. False: a recording's path only. |
| `VIDEO_FRAME_BY_TIME` | `True` | /frame takes a video time (0:37, 1:02.5) as well as a frame number, and shows the saved frame nearest that time. False: a frame number only. |
| `VIDEO_LOAD_MANY_NAMES` | `True` | /silentvideoload, /musicvideoload and /audiovideoload each take several names, as /songload does: /audiovideoload "clip a" "clip b" question loads both videos, each with its own sound ("and", a comma, "&", "+" or "vs" may stand between the names). A name after the first counts only when it is quoted and is a video's whole name (or its path) that the command loads; anything else is read as it is without this (as the question, or after /musicvideoload as a song and after /audiovideoload as a recording); after /silentvideoload a note says so when it looks like a video's name written in part or mistyped. False: one name per command; repeat the command for another video. |
| `AUDIO_LOAD_JOINING_WORDS` | `True` | /audioload reads a joining word between names as /songload does: /audioload "talk a" and "talk b" question (also ",", "&", "+" or "vs"). A joining word counts only when another name follows it; a quoted name there has to match an export, as with /songload. Not for the sound /audiovideoload loads, whose line is read as usual. False: the joining word and what follows it are the question. |
| `GAME_START_CLEARS_ALL` | `True` | Starting a game (/game) clears everything, as /persona does: songs, recordings, videos with their pictures, images, looked-up background and the conversation, so each character starts clean. False: the loaded songs, recordings and video reports (without their pictures) and the looked-up background go on into the game. |
| `CHAT_KEPT_WORDING` | `True` | What /clear (and a game's start, when it keeps anything) says it kept counts a loaded video's report as a video report rather than as looked-up background, and a game's start message says that /clearall also clears recordings (and any videos), and doesn't ask for a track when tracks are already there. False: the earlier wording, which counts a video's report as looked-up background and leaves out those notes. |
| `HELP_LOOKUP_AUDIO` | `True` | /help says /lookup also works with /audioload, and /lookup-search with /audioload and /audiovideoload (as they do). False: /help doesn't say so. |
| `QUIET_PLACEMENT_HINT` | `True` | /quiet typed in front of a load (/quiet /songload ...) says that /quiet goes after the names, instead of "Unknown command /quiet". False: "Unknown command /quiet". |
| `CHAT_HOWTO_GAMES_AND_FEATURES` | `True` | The default chat's notes on how to use Musiclyse (the part of its prompt it uses only when asked how the software works) also describe every game's character, as the /game menu describes them, and what works in a game; and /undo, /videoframe, /videoembed and /videostrip, /frame by time, loading several recordings (and several videos, with VIDEO_LOAD_MANY_NAMES), /audioreanalyse by name or folder, and /lookup with the audio commands. The default chat's own voice is unchanged. False: the notes don't describe these. |
| `APOSTROPHE_NOT_QUOTE` | `True` | A lone apostrophe is never a quote mark in the load commands (/songload, /audioload, /silentvideoload, /musicvideoload, /audiovideoload: names, further names, joining words, empty-quote menus, and lines with /lookup or /lookup-search) and /frame: a single quote opens a name only at the start of a word and closes it only at the end of one (before a space, a comma or the end of the line). So /songload "Song" 'cause I'm curious, 'cause... sends that as the question, 'Bob's Talk' is the name Bob's Talk, '' opens the menu as "" does, and 'cause Jones' still reads as a quoted name. (/lookup-search titles have read single quotes this way since 0.7.) False: a single quote pairs with the next one. |
| `VIDEO_LOAD_ALL_OR_NOTHING` | `True` | A /musicvideoload or /audiovideoload line loads completely or not at all: its songs or sounds are read (menus included) before any of its pictures load, so a name that matches nothing, or a cancelled menu, leaves nothing loaded (before, the pictures stayed loaded without their song or sound and there was no reply). Lines that load fully are not affected. False: the pictures can stay loaded without their song or sound, with no reply. |
| `HELP_LOOKUP_SEARCH_MENU` | `True` | /help and the default chat's notes on how to use Musiclyse describe /lookup-search's menu as it works: with LOOKUP_SEARCH_DRAFT_MENU and LOOKUP_SEARCH_ALWAYS_MENU on (as they are), every phrase opens a menu of the titles that contain it, to choose one or confirm the only one, and the line comes back for Enter. With either of those off, the wording is "a menu when a phrase is in several titles", which is then accurate. False: that wording always. |
| `VIDEO_LIST_STILLS` | `True` | Loading a video (/silentvideoload, /musicvideoload, /audiovideoload) also lists the stills the chat model sees with it: each one's video time and file name, and the folder the files are in (or that they're kept inside the report when there are no files beside it); and /frame says which stills it attached. A video already in the chat lists the stills it was loaded with, and /chatload lists those of the videos in the conversation it resumes. False: no such lists. |
| `VIDEO_STILLS_PEOPLE_FIRST` | `True` | The stills a loaded video comes with (VIDEO_CHAT_KEY_FRAMES) include at least one of each person who keeps appearing, from its "Who's on screen" list (up to the number of stills); the others are picked from different shots. For silent and audio videos, a mouth described as open doesn't count as singing (someone talking has theirs open too); being seen speaking in "Who's on screen" still counts. Videos already loaded in a chat keep the stills they came with. False: the stills are picked from different shots only, and an open mouth counts as singing in every video. |
| `VIDEO_FRAME_BY_PERSON` | `True` | /frame "video" A question (or "Person A") attaches up to 3 stills of Person A of the video's "Who's on screen" list, spread through their appearances, each labelled with the person and its time. Only the word right after the video's name is read this way, and only a capital letter from A to F; a video without the list, or without that person, says so. False: a frame number or a video time only. |
| `VIDEO_STILLS_COMMAND` | `True` | /videostills "name" (empty quotes: a menu) saves a contact sheet of the stills the chat model sees with a video -- those it was loaded with when it is loaded in this chat, else those its load command would bring now -- as stills-sheet.jpg beside its report, and opens it. Not in games. False: no such command. |
| `VIDEO_COMMAND_APOSTROPHES` | `True` | The video commands that read their whole line as arguments -- /videoframe, /videoembed, /videostrip, /videostills, the options of /silentvideoanalyse and /audiovideoanalyse, and the video batches -- read apostrophes as APOSTROPHE_NOT_QUOTE does (with it on): /videoframe "clip" 0:12 what's he holding? works instead of failing with "No closing quotation". A line without an apostrophe is read the same either way. (/musicvideoanalyse has its own setting, MUSICVIDEO_ANALYSE_APOSTROPHES.) False: an apostrophe in those lines fails with "No closing quotation". |
| `QUIET_ALONE_AUDIO_HINT` | `True` | /quiet typed on its own says that it goes with /songload or /audioload. False: it names /songload only. |
| `EXPORT_ONLY_NEW` | `True` | /songexport with no path (or a folder) exports only the saves that have no export yet where its options write one (--level, --wiki or --no-wiki, --ext, -o), or whose save has changed since its export (reanalysed, genres updated); /audioexport with no name (or a folder) likewise. --all exports every one again. A song or recording named on its own, or chosen from the menu, is always exported; so is everything with --stdout, --combine, or an option that changes what goes into an export (such as --no-lyrics or --max-tokens). With --wiki, a song with no Wikipedia articles goes in the no-wiki folder, so it is exported each time. False: every one is exported each time. |
| `ANALYSE_LANGUAGE_OPTION` | `True` | --language fr (or --language French, or the language's own name, --language Français; any capitals or accents) on /songanalyse, /songreanalyse, /musicvideoanalyse, /audioanalyse, /audioreanalyse (one recording, by file or name) and /audiovideoanalyse: Whisper uses that language for that one analysis, as WHISPER_LANGUAGE does for every one. Not for the batches (they say so). False: no such option. |
| `SINGLE_QUOTED_LONGER_NAMES` | `True` | With APOSTROPHE_NOT_QUOTE: a single-quoted song or recording name with an apostrophe at the end of a word inside it -- /songload 'The Somethin' Band - Somethin' Title' -- is read whole when that names an export (or a save, or a file); otherwise it ends at the first such apostrophe. False: it always ends at the first one. |
| `MUSICVIDEO_ANALYSE_APOSTROPHES` | `True` | /musicvideoanalyse reads apostrophes as the other video commands do (VIDEO_COMMAND_APOSTROPHES), so --name Don't works instead of failing with "No closing quotation". False: such a line fails that way. |
| `HELP_FRAME_PERSON_ONLY` | `True` | With VIDEO_FRAME_BY_TIME off and VIDEO_FRAME_BY_PERSON on, /help's line for /frame mentions people too. False: it says "<index>" only. |
| `PERSONA_SAVE_COMMANDS` | `True` | /personasave, on its own with a custom persona active (not the default assistant or a game), asks for a name and saves that persona's prompt under it in PERSONA_SAVE_FILE (a persona given a picture with /image-persona is saved with its picture: IMAGE_PERSONA_COMMAND); /personaload, on its own (in the default chat or a persona, not in a game), opens a menu of the saved names -- Enter loads one (checked exactly as /persona checks a description; the name is only for you, the chat model never sees it), d deletes, e renames, p shows the whole prompt and lets you edit it. False: no such commands. |
| `PERSONA_SAVE_FILE` | `"saved-personas.json"` | Beside the scripts |
| `IMAGE_PERSONA_COMMAND` | `True` | /image-persona "image file" (a path or web address, as a picture in a message is given), typed on the first line after a custom persona is approved -- before anything is sent to the chat -- gives the character a picture of how they look. One picture at a time. The picture alone is checked first, with its own rules (separate from how pictures in a conversation are handled): it is declined if Gemma considers it explicit, wouldn't engage with it in an ordinary conversation, it doesn't show one person or character (cartoon animals, robots and other fictional creatures count as characters), or it shows a real or drawn human who doesn't look 18 or over. A declined picture can be replaced by another until the first message. The persona then waits for your first message, with the picture giving its looks and outfit only (its time, place and everything else come from its description). /personasave also saves image personas: the picture is copied into PERSONA_IMAGE_FOLDER (beside PERSONA_SAVE_FILE), and /personaload, which marks them "(image based persona)", checks both the description and the picture before loading one. The old way (a /persona description pointing to "the person in this image", then the picture) is gone: such a description is an ordinary text persona. False: no /image-persona, and image personas work as in 0.9. |
| `PERSONA_IMAGE_FOLDER` | `"saved-persona-images"` | Where saved personas' pictures are kept, beside PERSONA_SAVE_FILE (IMAGE_PERSONA_COMMAND). |
| `PERSONA_STATUS_PICTURE` | `True` | /persona on its own says whether the current custom persona has a picture (IMAGE_PERSONA_COMMAND). False: it doesn't. |
| `HELP_TIDY` | `True` | /help's commands line up (each description in the same column), /audioload's line shows that it loads several recordings, and the note on chat saves says they keep recordings and videos too. False: none of these. |
| `HELP_FIT_WINDOW` | `True` | /help (and the list at start-up) fits the window: a description that doesn't fit wraps onto the next lines, starting under the description column; a command too long for its column has its description on the next line; notes wrap with an indent; /memory list, /memory on and /memory off are listed as three commands. The descriptions' words are the same. False: the list isn't fitted to the window. |
| `HELP_SECTION_GAPS` | `True` | /help (and the list at start-up) is easier to read: a blank line before each section's heading (HELP_SECTION_GAPS), the headings in bold where colours are shown (HELP_BOLD_HEADINGS), and the tip after the list ("To chat about a track ...") wrapped to the window instead of breaking mid-word (HELP_TIP_FIT_WINDOW). The commands and descriptions are the same. Each False turns that part off. |
| `HELP_BOLD_HEADINGS` | `True` | /help (and the list at start-up) is easier to read: a blank line before each section's heading (HELP_SECTION_GAPS), the headings in bold where colours are shown (HELP_BOLD_HEADINGS), and the tip after the list ("To chat about a track ...") wrapped to the window instead of breaking mid-word (HELP_TIP_FIT_WINDOW). The commands and descriptions are the same. Each False turns that part off. |
| `HELP_TIP_FIT_WINDOW` | `True` | /help (and the list at start-up) is easier to read: a blank line before each section's heading (HELP_SECTION_GAPS), the headings in bold where colours are shown (HELP_BOLD_HEADINGS), and the tip after the list ("To chat about a track ...") wrapped to the window instead of breaking mid-word (HELP_TIP_FIT_WINDOW). The commands and descriptions are the same. Each False turns that part off. |
| `CLEAR_ON_ITS_OWN` | `True` | /clear and /clearall with anything after them clear nothing and say to type them on their own (before, the words after them were dropped and the clear went ahead). Each False turns that change off (the earlier behaviour is given in brackets where it isn't obvious). |
| `QUIET_WITH_VIDEO_LOADS` | `True` | /quiet on a /silentvideoload line is taken off the line, as a silent video load without a question doesn't reply anyway (before, the line was answered with /quiet's hint). On a /musicvideoload, /audiovideoload or /hybridvideoload line, /quiet loads without a reply (QUIET_EXPORT_VIDEO_LOADS in the development settings). Each False turns that change off (the earlier behaviour is given in brackets where it isn't obvious). |
| `SILENTVIDEO_LOAD_USAGE` | `True` | /silentvideoload typed on its own says how to use it, as /songload and /audioload do. Each False turns that change off (the earlier behaviour is given in brackets where it isn't obvious). |
| `UNKNOWN_COMMAND_SUGGEST` | `True` | An unknown command names the nearest command, when one is close, and /help. Each False turns that change off (the earlier behaviour is given in brackets where it isn't obvious). |
| `VIDEO_ANALYSE_SHOWS_NAME` | `True` | When /silentvideoanalyse finishes, the line on loading the report gives the video's name when that name loads it (it gave the report's path only). Each False turns that change off (the earlier behaviour is given in brackets where it isn't obvious). |
| `SONG_REANALYSE_BY_NAME` | `True` | /songreanalyse takes a saved song's name, or empty quotes for a menu, as /audioreanalyse does; the song is analysed again from its original file. A folder is refused: reanalysis is one song at a time. Each False turns that change off (the earlier behaviour is given in brackets where it isn't obvious). |
| `AUDIO_REANALYSE_ONE_FILE` | `True` | /audioreanalyse given a folder says it analyses one recording at a time. Each False turns that change off (the earlier behaviour is given in brackets where it isn't obvious). |
| `HELP_SONGLOAD_MENU` | `True` | /songload: empty quotes open a menu. Each False turns that change off (the earlier behaviour is given in brackets where it isn't obvious). |
| `HELP_LOOKUP_VIDEO_LOADS` | `True` | /lookup's line lists the video loads it goes with. Each False turns that change off (the earlier behaviour is given in brackets where it isn't obvious). |
| `HELP_VIDEO_TOOL_NAMES` | `True` | /videoembed, /videostrip and /videoframe: a video's name, or empty quotes. Each False turns that change off (the earlier behaviour is given in brackets where it isn't obvious). |
| `HELP_BATCH_IF_THERE_IS_ONE` | `True` | The batches' default folder is used "if there is one". Each False turns that change off (the earlier behaviour is given in brackets where it isn't obvious). |
| `HELP_WRAP_LONG_COMMANDS` | `True` | A command longer than the window wraps instead of running past its edge. Each False turns that change off (the earlier behaviour is given in brackets where it isn't obvious). |
| `SONG_EXPORT_NO_SAVES_NOTE` | `True` | /songexport with no path when there are no saved songs yet (no saved-songs folder, or nothing in it) says so and how to make one, as /audioexport does. False: the exporter's own usage error. |
| `EMPTY_STATE_MESSAGES` | `True` | When there is nothing yet, the commands say so the same way: /chatload with no saved conversations, a silent video load, /videostills or /videostrip with no video analyses (or none of that name), and /songbatch with no folder (worded as /audiobatch and the video batches). False: the earlier wording ("... failed: ..."). |
| `VIDEO_BATCH_COMMANDS` | `True` | /silentvideobatch, /musicvideobatch and /audiovideobatch [folder] [video options]: each video in the folder (non-recursive) analysed as its command would analyse it, with the name it gets when Enter is pressed at the name question; each video in its own process; videos already done are skipped, and a music or audio video with only one half done gets the other half. With no folder given, the folder with its name below beside this script; when there is none, the command says so and stops. False: no video batch commands. |
| `SILENTVIDEO_BATCH_DEFAULT_FOLDER` | `"silentvideobatch"` | Goes with VIDEO_BATCH_COMMANDS (see its description). |
| `MUSICVIDEO_BATCH_DEFAULT_FOLDER` | `"musicvideobatch"` | Goes with VIDEO_BATCH_COMMANDS (see its description). |
| `AUDIOVIDEO_BATCH_DEFAULT_FOLDER` | `"audiovideobatch"` | Goes with VIDEO_BATCH_COMMANDS (see its description). |

### Other settings

| Variable | Default | Description |
|---|---|---|
| `SCAN_IMAGE_OPTIONS` | `True` | /songanalyse, /songreanalyse and /musicvideoanalyse take two image options. --cover "<image>" the track's cover for this scan, in place of any artwork in the file: it is described, used to work out who sings, saved and exported like embedded artwork. --photo "<image>" a picture of the artist, used only to work out who sings (shown to that step as a photo of the artist, not as the cover). It isn't saved; the cover stays the cover. With either one, /musicvideoanalyse scans the song again even when it is already saved. False: the options aren't offered. |

### Audio: speech and other non-song audio

| Variable | Default | Description |
|---|---|---|
| `AUDIO_COMMANDS` | `True` | /audioanalyse, /audioreanalyse, /audiobatch, /audioexport and /audioload (their names are in section 3): the sound of a recording that isn't a song -- an interview, a talk, a podcast, a video's soundtrack -- analysed (speech and its transcript, the voice, background music, other sounds), saved, exported and loaded into the chat. Each file is analysed in its own process, with one model loaded at a time; the song analysis is not changed. False: no audio commands. |
| `AUDIO_SAVE_DIR` | `os.path.join(".", "saved-audio")` | Audio analyses are saved here, apart from songs |
| `AUDIO_EXPORT_DIR` | `os.path.join(AUDIO_SAVE_DIR, "llm-ready")` | /audioexport writes here; /audioload looks here |
| `AUDIO_BATCH_DEFAULT_FOLDER` | `"audiobatch"` | A bare /audiobatch (no folder given) analyses the folder with this name beside the script; when there is none, it says so and stops. |
| `AUDIO_CHAT_HOWTO` | `True` | The chat's notes on how to use Musiclyse (the default chat has them) also describe the audio commands. False: they don't mention them. |

### The chat guide and its wording (exporter)

| Variable | Default | Description |
|---|---|---|
| `WIKI_OFF_BY_DEFAULT` | `True` | Wikipedia background only with --wiki (--no-wiki still accepted). False: exports have Wikipedia background unless --no-wiki is given. |

### Reading saves and writing exports (exporter)

| Variable | Default | Description |
|---|---|---|
| `DEFAULT_INPUT_SAVED_SONGS` | `True` | No input named: export every save in saved-songs (beside this script). False: the exporter needs a file or folder named. |
| `PERSONAL_SETTINGS_FILE` | `"musiclyse-my-settings.py"` | A file of your own changed settings, beside the scripts, read on top of this file (see PERSONAL_SETTINGS_FILE in the main script's part). "" (or no such file): only this file is read. |

## Command names

Every command's spelling can be changed in the settings file (or your own `musiclyse-my-settings.py`):

| Variable | Default |
|---|---|
| `ANALYSE_FLAG` | `"/songanalyse"` |
| `REANALYSE_FLAG` | `"/songreanalyse"` |
| `BATCH_FLAG` | `"/songbatch"` |
| `LOAD_FLAG` | `"/songload"` |
| `LOOKUP_FLAG` | `"/lookup"` |
| `LOOKUP_SEARCH_FLAG` | `"/lookup-search"` |
| `WIKI_DELETE_FLAG` | `"/wikidelete"` |
| `CLEAR_FLAG` | `"/clear"` |
| `CLEAR_ALL_FLAG` | `"/clearall"` |
| `PERSONA_FLAG` | `"/persona"` |
| `PERSONA_SAVE_FLAG` | `"/personasave"` |
| `PERSONA_LOAD_FLAG` | `"/personaload"` |
| `IMAGE_PERSONA_FLAG` | `"/image-persona"` |
| `MUSICVIDEO_ANALYSE_FLAG` | `"/musicvideoanalyse"` |
| `MUSICVIDEO_LOAD_FLAG` | `"/musicvideoload"` |
| `SILENTVIDEO_ANALYSE_FLAG` | `"/silentvideoanalyse"` |
| `SILENTVIDEO_LOAD_FLAG` | `"/silentvideoload"` |
| `AUDIOVIDEO_ANALYSE_FLAG` | `"/audiovideoanalyse"` |
| `AUDIOVIDEO_LOAD_FLAG` | `"/audiovideoload"` |
| `HYBRIDVIDEO_ANALYSE_FLAG` | `"/hybridvideoanalyse"` |
| `HYBRIDVIDEO_LOAD_FLAG` | `"/hybridvideoload"` |
| `SILENTVIDEO_BATCH_FLAG` | `"/silentvideobatch"` |
| `MUSICVIDEO_BATCH_FLAG` | `"/musicvideobatch"` |
| `AUDIOVIDEO_BATCH_FLAG` | `"/audiovideobatch"` |
| `AUDIO_ANALYSE_FLAG` | `"/audioanalyse"` |
| `AUDIO_REANALYSE_FLAG` | `"/audioreanalyse"` |
| `AUDIO_BATCH_FLAG` | `"/audiobatch"` |
| `AUDIO_EXPORT_FLAG` | `"/audioexport"` |
| `AUDIO_LOAD_FLAG` | `"/audioload"` |
| `EXPORT_FLAG` | `"/songexport"` |
| `SONGFORMER_FLAG` | `"/songformer"` |
| `HELP_FLAG` | `"/help"` |
| `ABOUT_FLAG` | `"/about"` |
| `GAME_FLAG` | `"/game"` |
| `GAME_EXIT_FLAG` | `"/game-exit"` |
| `QUIET_FLAG` | `"/quiet"` |
| `THINK_FLAG` | `"/think"` |
| `DEBUG_FLAG` | `"/debug"` |
| `DEEPTALK_FLAG` | `"/deeptalk"` |
| `AGAIN_FLAG` | `"/again"` |
| `CHECK_FLAG` | `"/check"` |
| `SESSIONSETTINGS_FLAG` | `"/sessionsettings"` |
| `PLAY_FLAG` | `"/play"` |
| `SONGFIND_FLAG` | `"/songfind"` |
| `SIMILAR_FLAG` | `"/similar"` |
| `LIBRARY_FLAG` | `"/library"` |
| `LOOKUP_FULL_SEARCH_FLAG` | `"/lookup-full-search"` |
| `LOOKUP_FULL_FLAG` | `"/lookup-full"` |
| `EXIT_FLAG` | `"/exit"` |
| `QUIT_FLAG` | `"/quit"` |
| `UNDO_FLAG` | `"/undo"` |
| `MEMORY_FLAG` | `"/memory"` |
| `STILLS_FLAG` | `"/stills"` |

## Environment overrides

These are environment variables, not settings. Set them before starting Musiclyse.

| Variable | Fallback | Description |
|---|---|---|
| `MOSS_MUSIC_CODE_DIR` | beside the script, then `~/MOSS-Music` | The MOSS-Music code folder when the setting of the same name is `None`. |
| `PYTORCH_MPS_HIGH_WATERMARK_RATIO` | `"0.0"` | PyTorch's MPS allocator upper watermark (no upper limit); an existing value wins. |
| `PYTORCH_MPS_LOW_WATERMARK_RATIO` | `"0.6"` | PyTorch's MPS allocator cleanup watermark; an existing value wins. |

## Renamed since 0.8

| 0.8 | 0.9 |
|---|---|
| `/analyse` | `/songanalyse` |
| `/reanalyse` | `/songreanalyse` |
| `/batch` | `/songbatch` |
| `/export` | `/songexport` |
| `/load` | `/songload` |
| `/videoanalyse` | `/silentvideoanalyse` |
| `/videoload` | `/silentvideoload` |

Typing an old name says what the command is called now (`COMMAND_OLD_NAMES`). Settings of 0.8 that no longer exist have been left out of this reference; every setting listed here is in `musiclyse-0.9.2-settings.py`.




# Possible future features:

These are a few things that I want to implement in the future but so far haven't done

* Most development of my project has been AI assisted with the help of several LLMs. I've been designing the architecture and testing builds, however those with better coding knowledge could probably help patch any issues that Claude Opus 5.5 is unable to.
* Further improved timestamp labelling
* Further improved estimated era accuracy for songs without a year tag



![A Gourlish Vibe Project](https://gourlish.altervista.org/musiclyse/GourlishVibeProject.png)
