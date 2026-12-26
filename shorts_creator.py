#!/usr/bin/env python3
"""
Automatic YouTube Shorts Creation App
Downloads videos, generates subtitles, and identifies themes for shorts.
"""

import os
import re
import json
import argparse
import subprocess
import gc
import pty
import configparser
from pathlib import Path
from typing import Dict, List, Optional
import yt_dlp

from transcribe_whisper import TranscribeWhisper


def load_settings(settings_file: str = 'settings.ini') -> configparser.ConfigParser:
    """Load settings from settings.ini file."""
    config = configparser.ConfigParser()

    if Path(settings_file).exists():
        config.read(settings_file)
        # Ensure new theme keys exist even if file was old
        if 'theme' not in config:
            config['theme'] = {}
        
        theme_defaults = {
            'min_duration': '30',
            'max_duration': '240',
            'ai_enabled': 'true',
            'ai_model': 'llama3',
            'ai_provider': 'ollama',
            'window_duration': '600',
            'window_overlap': '120',
            'theme_cap': '50',
            'target_themes_per_window': '8'
        }
        for key, value in theme_defaults.items():
            if key not in config['theme']:
                config['theme'][key] = value
                
        return config
    else:
        # Create default settings if file doesn't exist
        config['whisper'] = {
            'model': 'small',      # Whisper model size (tiny, base, small, medium, large)
            'language': 'ar',      # Default transcription language
            'task': 'transcribe'   # Task type (transcribe or translate)
        }
        config['video'] = {
            'output_dir': 'videos',       # Where to store processed content
            'aspect_ratio': '9:16',       # Output video shape
            'resolution_width': '1080',   # Standard vertical width
            'resolution_height': '1920',  # Standard vertical height
            'codec': 'libx264',           # Video encoder
            'preset': 'medium',           # Encoding speed/quality preset
            'crf': '23'                   # Quality factor (lower is higher quality)
        }
        config['subtitle'] = {
            'max_subtitle_lines': '2',    # Maximum number of lines for subtitles
            'font_name': 'Avenir Black',         # Subtitle font
            'font_size': '24',            # Base font size
            'primary_colour': '&HFFFFFF', # Text color (ASS format)
            'back_colour': '&H80000000',  # Background color with transparency
            'outline_colour': '&H00000000', # Text outline color
            'alignment': '2',             # Text alignment (2 = Bottom Center)
            'margin_v': '35'              # Vertical distance from edge
        }
        config['theme'] = {
            'min_duration': '30',         # Minimum clip length in seconds
            'max_duration': '240',        # Maximum clip length in seconds
            'ai_enabled': 'true',         # Whether to use LLM for theme boundary detection
            'ai_model': 'llama3',         # Local LLM model name (via Ollama)
            'ai_provider': 'ollama',      # LLM backend provider
            'window_duration': '600',     # Segment length for AI processing (seconds)
            'window_overlap': '120',      # Overlap between AI segments to prevent cut themes
            'theme_cap': '50',            # Global limit on total themes per video
            'target_themes_per_window': '8' # How many themes to aim for in each 10-min window
        }
        config['folder'] = {
            'naming_scheme': 'numbered',  # Folder naming pattern
            'number_padding': '3'         # Padding for folder numbers (e.g., 001)
        }

        # Save default settings
        with open(settings_file, 'w') as f:
            config.write(f)

        return config


# Load settings at module level
settings = load_settings()


def write_srt(segments, file):
    """Write segments to SRT format."""
    for i, segment in enumerate(segments, start=1):
        # Format timestamps: 00:00:00,000
        start = format_timestamp(segment['start'])
        end = format_timestamp(segment['end'])
        text = segment['text'].strip()

        file.write(f"{i}\n")
        file.write(f"{start} --> {end}\n")
        file.write(f"{text}\n\n")


def format_timestamp(seconds: float) -> str:
    """Format seconds to timestamp string."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    ms = int((seconds % 1) * 1000)

    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


class YouTubeShortsCreator:
    """Main class for creating YouTube shorts from long-form videos."""

    def __init__(self, base_dir: str = "videos"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)

    def sanitize_title(self, title: str) -> str:
        """Sanitize video title for use as folder and file name."""
        # Remove ALL non-alphanumeric characters except underscore and hyphen
        # This ensures safety for all platforms and avoids FFmpeg escaping issues
        sanitized = re.sub(r'[^a-zA-Z0-9_\-]', '_', title)
        # Replace multiple underscores with single underscore
        sanitized = re.sub(r'_+', '_', sanitized)
        # Remove leading/trailing underscores
        sanitized = sanitized.strip('_')
        # Limit length
        return sanitized[:100]

    def get_next_folder_number(self) -> int:
        """Get the next folder number."""
        existing = [d for d in self.base_dir.iterdir() if d.is_dir()]
        if not existing:
            return 1

        numbers = []
        for folder in existing:
            match = re.match(r'(\d+)_', folder.name)
            if match:
                # Only count folders that actually have video files
                folder_path = self.base_dir / folder.name
                has_video = any(folder_path.glob("*.mp4")) or any(folder_path.glob("*.mkv")) or any(folder_path.glob("*.webm"))
                if has_video:
                    numbers.append(int(match.group(1)))

        return max(numbers) + 1 if numbers else 1

    def download_video(self, url: str, resolution: str = 'best', progress_callback=None) -> Dict[str, str]:
        """Download YouTube video in specified quality."""
        def _log_msg(msg):
            if progress_callback:
                progress_callback(msg)
            else:
                print(msg)

        _log_msg(f"Downloading video from: {url} (resolution: {resolution})")

        # Get video info first
        ydl_opts_info = {
            'quiet': True,
            'no_warnings': True,
        }

        with yt_dlp.YoutubeDL(ydl_opts_info) as ydl:
            info = ydl.extract_info(url, download=False)
            title = info.get('title', 'unknown_title')
            sanitized_title = self.sanitize_title(title)

        # Check if folder with this title already exists
        existing_folder = None
        for folder in self.base_dir.iterdir():
            if folder.is_dir() and folder.name.endswith(sanitized_title):
                # Found existing folder with same title
                existing_folder = folder
                break

        if existing_folder:
            # Reuse existing folder
            output_folder = existing_folder
            # Extract folder number from existing folder name
            folder_num = int(existing_folder.name.split('_')[0])
            _log_msg(f"Reusing existing folder: {output_folder}")
        else:
            # Create new folder
            folder_num = self.get_next_folder_number()
            folder_name = f"{folder_num:03d}_{sanitized_title}"
            output_folder = self.base_dir / folder_name
            output_folder.mkdir(exist_ok=True)
            _log_msg(f"Created folder: {output_folder}")

        # Map resolution to yt-dlp format string
        format_map = {
            'best': 'bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best',
            '1080': 'bestvideo[height<=1080][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=1080]+bestaudio/best[height<=1080]',
            '720': 'bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=720]+bestaudio/best[height<=720]',
            '480': 'bestvideo[height<=480][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=480]+bestaudio/best[height<=480]',
            '360': 'bestvideo[height<=360][ext=mp4]+bestaudio[ext=m4a]/bestvideo[height<=360]+bestaudio/best[height<=360]',
        }

        # Download video
        def ydl_progress_hook(d):
            """Progress hook for yt-dlp to log download progress."""
            if d['status'] == 'downloading':
                downloaded = d.get('downloaded_bytes', 0)
                total = d.get('total_bytes') or d.get('total_bytes_estimate') or 0
                if total > 0:
                    percent = (downloaded / total) * 100
                    _log_msg(f"[download] {percent:.1f}%")
            elif d['status'] == 'finished':
                _log_msg("[download] 100%")

        ydl_opts_download = {
            'format': format_map.get(resolution, format_map['best']),
            'outtmpl': str(output_folder / f'{sanitized_title}.%(ext)s'),
            'quiet': True,
            'no_warnings': True,
            'progress_hooks': [ydl_progress_hook]
        }

        with yt_dlp.YoutubeDL(ydl_opts_download) as ydl:
            ydl.download([url])

        # Find downloaded video file
        video_files = list(output_folder.glob("*.mp4"))
        video_path = video_files[0] if video_files else None

        # Optimize video for seeking (faststart)
        if video_path:
            _log_msg("Optimizing video for streaming (faststart)...")
            try:
                optimized_path = output_folder / f"{video_path.stem}_temp.mp4"
                result = subprocess.run([
                    'ffmpeg', '-i', str(video_path),
                    '-c', 'copy',  # Copy streams without re-encoding (fast)
                    '-movflags', 'faststart',
                    str(optimized_path)
                ], capture_output=True, text=True)

                if result.returncode == 0:
                    # Replace original with optimized
                    video_path.unlink()
                    optimized_path.rename(video_path)
                    _log_msg("Video optimization complete")
                else:
                    _log_msg(f"Warning: Optimization failed - {result.stderr}")
                    # Clean up temp file if it exists
                    if optimized_path.exists():
                        optimized_path.unlink()
            except FileNotFoundError:
                _log_msg("Warning: ffmpeg not found, skipping optimization")
            except Exception as e:
                _log_msg(f"Warning: Optimization failed - {e}")

        return {
            'folder': str(output_folder),
            'title': title,
            'sanitized_title': sanitized_title,
            'video_path': str(video_path) if video_path else None,
            'url': url,
            'folder_number': folder_num
        }

    def process_local_video(self, video_path: str, progress_callback=None) -> Dict[str, str]:
        """Process a local video file by copying it to the project structure."""
        def _log_msg(msg):
            if progress_callback:
                progress_callback(msg)
            else:
                print(msg)

        import shutil
        import unicodedata

        # Handle special characters in filename (like full-width question mark "？")
        # Use the path directly without resolve() to avoid encoding issues
        video_file = Path(video_path)

        _log_msg(f"Looking for video file: {video_path}")
        _log_msg(f"Absolute path would be: {video_file.resolve()}")

        if not video_file.exists():
            # If direct path doesn't work, try globbing for the file
            # This handles encoding issues with special characters
            parent_dir = video_file.parent
            filename_stem = video_file.stem

            _log_msg(f"File not found at direct path. Searching in: {parent_dir}")
            _log_msg(f"Filename stem: {filename_stem}")

            # Normalize unicode for comparison (handles full-width vs half-width characters)
            def normalize_filename(name):
                """Normalize unicode characters (NFKC decomposes full-width to half-width)"""
                # Also normalize spaces and special characters
                return unicodedata.normalize('NFKC', name).lower().replace(' ', '_').replace(':', '')

            normalized_stem = normalize_filename(filename_stem)
            _log_msg(f"Normalized stem: {normalized_stem}")

            # Try exact glob first
            possible_files = list(parent_dir.glob(f"{filename_stem}*.mp4")) + list(parent_dir.glob(f"{filename_stem}*.MP4"))
            _log_msg(f"Exact glob found: {len(possible_files)} files")

            # If not found, search recursively in base_dir
            if not possible_files:
                _log_msg(f"Searching recursively in base_dir: {self.base_dir}")
                base_mp4s = list(self.base_dir.glob("**/*.mp4")) + list(self.base_dir.glob("**/*.MP4"))
                _log_msg(f"Found {len(base_mp4s)} MP4 files in base_dir recursive search")

                # Filter by normalized name matching
                matching_files = []
                for f in base_mp4s:
                    f_normalized = normalize_filename(f.stem)
                    # Check if normalized names match
                    if f_normalized == normalized_stem or f_normalized.endswith(normalized_stem) or normalized_stem.endswith(f_normalized):
                        matching_files.append(f)
                        _log_msg(f"  MATCH: {f.stem} -> {f_normalized}")

                possible_files = matching_files

            if possible_files:
                video_file = possible_files[0]
                _log_msg(f"Found video using glob search: {video_file}")
            else:
                raise FileNotFoundError(f"Video file not found: {video_path}\n(searched in: {parent_dir} and {self.base_dir})")

        # Check if video is already in the correct folder structure (videos/XXX_name/)
        parent_folder = video_file.parent
        folder_name = parent_folder.name

        # Check if parent is the base_dir and folder matches the pattern XXX_name
        if parent_folder.parent.resolve() == self.base_dir.resolve():
            # Folder name should start with 3 digits and underscore

            if re.match(r'^\d{3}_', folder_name):
                # Already in correct structure, use existing folder
                _log_msg(f"Video already in correct folder structure: {parent_folder}")
                folder_num = int(folder_name.split('_')[0])
                filename = video_file.stem
                return {
                    'folder': str(parent_folder),
                    'title': filename,
                    'sanitized_title': self.sanitize_title(filename),
                    'video_path': str(video_file),
                    'url': 'Local video source (not downloaded from YouTube)',
                    'folder_number': folder_num,
                    'is_local': True
                }

        # Not in correct structure, create new folder
        filename = video_file.stem  # filename without extension
        sanitized_title = self.sanitize_title(filename)

        # Check if folder with this title already exists
        existing_folder = None
        for folder in self.base_dir.iterdir():
            if folder.is_dir() and folder.name.endswith(sanitized_title):
                # Found existing folder with same title
                existing_folder = folder
                break

        if existing_folder:
            # Reuse existing folder
            output_folder = existing_folder
            # Extract folder number from existing folder name
            folder_num = int(existing_folder.name.split('_')[0])
            _log_msg(f"Reusing existing folder: {output_folder}")
        else:
            # Create new folder
            folder_num = self.get_next_folder_number()
            folder_name = f"{folder_num:03d}_{sanitized_title}"
            output_folder = self.base_dir / folder_name
            output_folder.mkdir(exist_ok=True)
            _log_msg(f"Created folder: {output_folder}")

        # Copy video to project folder
        # Use sanitized filename to avoid FFmpeg issues with special characters
        output_video_path = output_folder / f"{sanitized_title}{video_file.suffix}"
        shutil.copy2(video_file, output_video_path)
        _log_msg(f"Copied video to: {output_video_path}")

        # Optimize video for seeking (faststart)
        _log_msg("Optimizing video for streaming (faststart)...")
        try:
            optimized_path = output_folder / f"{output_video_path.stem}_temp.mp4"
            result = subprocess.run([
                'ffmpeg', '-i', str(output_video_path),
                '-c', 'copy',  # Copy streams without re-encoding (fast)
                '-movflags', 'faststart',
                str(optimized_path)
            ], capture_output=True, text=True)

            if result.returncode == 0:
                # Replace original with optimized
                output_video_path.unlink()
                optimized_path.rename(output_video_path)
                _log_msg("Video optimization complete")
            else:
                _log_msg(f"Warning: Optimization failed - {result.stderr}")
                # Clean up temp file if it exists
                if optimized_path.exists():
                    optimized_path.unlink()
        except FileNotFoundError:
            _log_msg("Warning: ffmpeg not found, skipping optimization")
        except Exception as e:
            _log_msg(f"Warning: Optimization failed - {e}")

        return {
            'folder': str(output_folder),
            'title': filename,
            'sanitized_title': sanitized_title,
            'video_path': str(output_video_path),
            'url': 'Local video source (not downloaded from YouTube)',
            'folder_number': folder_num,
            'is_local': True
        }

    def create_video_info(self, video_info: Dict[str, str], progress_callback=None) -> None:
        """Create video info.txt file."""
        def _log_msg(msg):
            if progress_callback:
                progress_callback(msg)
            else:
                print(msg)

        info_path = Path(video_info['folder']) / 'video info.txt'

        content = f"""Video Information
==================
Title: {video_info['title']}
Source: {video_info['url']}
Folder: {video_info['folder']}
Folder Number: {video_info['folder_number']}
Video Path: {video_info['video_path']}
"""

        with open(info_path, 'w', encoding='utf-8') as f:
            f.write(content)

        _log_msg(f"Created video info file: {info_path}")

    def generate_subtitles(self, video_info: Dict[str, str], model_size: str = None, language: str = None, progress_callback=None, cancel_check=None) -> str:
        """Generate subtitles using Whisper transcription class.

        Args:
            video_info: Dict with 'video_path' and 'folder' keys
            model_size: Whisper model size ('base', 'small', 'medium', 'large')
            language: Language code or None for auto-detect
            progress_callback: Optional callback for progress updates
            cancel_check: Optional function that returns True if task should be cancelled

        Returns:
            Path to generated SRT file
        """
        # Check for cancellation
        if cancel_check and cancel_check():
            raise Exception("Cancelled by user")

        # Use settings if model_size not provided
        if model_size is None:
            model_size = settings.get('whisper', 'model')

        # Use language parameter if provided, otherwise get from settings
        if language is None:
            language = settings.get('whisper', 'language')
        # Use None for auto language detection (supports mixed content)
        if language and language.lower() in ('auto', 'none', ''):
            language = None

        # Create transcriber instance
        transcriber = TranscribeWhisper(model_size, language)

        # Prepare resources (stop Ollama, clear CUDA cache)
        transcriber.prepare_resources()

        # Load Whisper model
        transcriber.load_model(progress_callback)

        # Final check before transcription starts
        if cancel_check and cancel_check():
            raise Exception("Cancelled by user")

        # Get task from settings
        task = settings.get('whisper', 'task')

        # Run transcription
        video_path = video_info['video_path']
        folder = video_info['folder']
        srt_path = transcriber.transcribe(
            video_path,
            folder,
            task,
            progress_callback,
            cancel_check=cancel_check
        )

        # Free GPU resources for subsequent AI tasks (like theme generation)
        transcriber.release_model()

        return srt_path

    def generate_themes(self, video_info: Dict[str, str], ai_generator=None, model_size='base', language=None, progress_callback=None, cancel_check=None) -> None:
        """Generate themes for YouTube Shorts from subtitles."""
        def _log_msg(msg):
            if progress_callback:
                progress_callback(msg)
            else:
                print(msg)

        # Check for cancellation
        if cancel_check and cancel_check():
            raise Exception("Cancelled by user")

        # Use provided language or get from settings
        if not language:
            language = settings.get('whisper', 'language')
            
        # Use None for auto language detection
        if language and language.lower() in ('auto', 'none', ''):
            language = None
        language_display = language if language else 'auto'

        # Read from SRT file for both transcript and timing
        srt_file = Path(video_info['folder']) / f"{Path(video_info['video_path']).stem}.srt"

        if not srt_file.exists():
            _log_msg("No subtitle file found, skipping theme generation.")
            return

        _log_msg("Generating themes for shorts...")
        _log_msg("Progress: 0%")

        # Parse SRT to get segments with timing
        segments = self._parse_srt_segments(srt_file)

        # Extract transcript text from segments
        transcript = ' '.join(seg['text'] for seg in segments)

        # Identify themes - use AI for boundary detection if available, otherwise pattern-based
        ai_used = False
        ai_model = None
        themes = []

        if ai_generator and ai_generator.is_available():
            _log_msg(f"  Using AI ({ai_generator.model}) for theme identification...")
            ai_used = True
            ai_model = ai_generator.model

            # Get window settings from config
            window_duration = int(settings.get('theme', 'window_duration', fallback=600))
            window_overlap = int(settings.get('theme', 'window_overlap', fallback=120))
            target_per_window = int(settings.get('theme', 'target_themes_per_window', fallback=8))

            # Use AI to identify theme boundaries with progress updates and cancellation support
            ai_themes = ai_generator.identify_theme_boundaries(
                segments, 
                progress_callback=progress_callback, 
                cancel_check=cancel_check,
                window_duration=window_duration,
                window_overlap=window_overlap,
                target_themes_per_window=target_per_window
            )

            if ai_themes:
                _log_msg(f"    AI identified {len(ai_themes)} themes")
                # Convert AI themes to standard format
                for ai_theme in ai_themes:
                    # Check for cancellation during conversion
                    if cancel_check and cancel_check():
                        raise Exception("Cancelled by user")

                    # Find segments within this time range
                    theme_segments = [
                        s for s in segments
                        if s['start'] >= ai_theme['start_time'] and s['end'] <= ai_theme['end_time']
                    ]

                    if theme_segments:
                        combined_text = ' '.join(s['text'] for s in theme_segments)
                        themes.append({
                            'start': self._format_timestamp(ai_theme['start_time']),
                            'end': self._format_timestamp(ai_theme['end_time']),
                            'duration': self._format_duration(ai_theme['duration']),
                            'text': combined_text[:800],
                            'type': 'ai'
                        })

                # Use AI to generate titles for AI-identified themes
                total_themes = len(themes)
                for idx, theme in enumerate(themes):
                    # Check for cancellation during title generation
                    if cancel_check and cancel_check():
                        raise Exception("Cancelled by user")

                    progress = int((idx + 1) / total_themes * 100)
                    _log_msg(f"Progress: {progress}%")
                    ai_title = ai_generator.generate_title(theme['text'], theme['duration'])
                    if ai_title:
                        theme['title'] = ai_title
                        _log_msg(f"    Theme {idx + 1}: {ai_title[:50]}...")
                    else:
                        theme['title'] = self._generate_theme_title(theme['text'])

                    # Generate reason
                    ai_reason = ai_generator.generate_reason(theme['text'], theme['title'])
                    if ai_reason:
                        theme['reason'] = ai_reason
                    else:
                        theme['reason'] = self._get_theme_reason(theme['text'])

        # Fallback to pattern-based if AI didn't return themes
        if not themes:
            if ai_used:
                _log_msg("    AI boundary detection failed, using pattern-based approach")

            # Final check before pattern-based identification
            if cancel_check and cancel_check():
                raise Exception("Cancelled by user")

            themes = self._identify_themes(segments, transcript)

            # Use AI to generate better titles if available
            if ai_generator and ai_generator.is_available():
                total_themes = len(themes)
                for idx, theme in enumerate(themes):
                    # Check for cancellation during title generation
                    if cancel_check and cancel_check():
                        raise Exception("Cancelled by user")

                    progress = int((idx + 1) / total_themes * 100)
                    _log_msg(f"Progress: {progress}%")
                    ai_title = ai_generator.generate_title(theme['text'], theme['duration'])
                    if ai_title:
                        theme['title'] = ai_title
                        _log_msg(f"    Theme {idx + 1}: {ai_title[:50]}...")

                    # Also try to generate a better reason
                    ai_reason = ai_generator.generate_reason(theme['text'], theme['title'])
                    if ai_reason:
                        theme['reason'] = ai_reason
                    else:
                        theme['reason'] = self._get_theme_reason(theme['text'])
            else:
                # Add pattern-based titles and reasons
                total_themes = len(themes)
                for idx, theme in enumerate(themes):
                    # Check for cancellation
                    if cancel_check and cancel_check():
                        raise Exception("Cancelled by user")

                    progress = int((idx + 1) / total_themes * 100)
                    _log_msg(f"Progress: {progress}%")
                    theme['title'] = self._generate_theme_title(theme['text'])
                    theme['reason'] = self._get_theme_reason(theme['text'])

        # Final check before writing file
        if cancel_check and cancel_check():
            raise Exception("Cancelled by user")

        # Save themes to markdown file
        themes_path = Path(video_info['folder']) / 'themes.md'
        with open(themes_path, 'w', encoding='utf-8') as f:
            f.write(f"# Themes for YouTube Shorts\n\n")
            f.write(f"**Video:** {video_info['title']}\n\n")
            total_duration = self._format_duration(segments[-1]['end']) if segments else 'N/A'
            f.write(f"**Total Duration:** {total_duration}\n\n")
            f.write(f"**Number of Themes:** {len(themes)}\n\n")
            f.write(f"**Whisper Model:** {model_size}\n\n")
            f.write(f"**Language:** {language_display}\n\n")

            # Indicate whether AI was used for title generation
            if ai_used:
                f.write(f"**Title Generation:** AI-powered ({ai_model})\n\n")
            else:
                f.write(f"**Title Generation:** Pattern-based\n\n")

            f.write(f"---\n\n")

            if themes:
                # Summary table at the top
                f.write(f"## Theme Summary\n\n")
                f.write(f"| # | Theme | Duration | Time Range |\n")
                f.write(f"|---|-------|----------|------------|\n")
                for i, theme in enumerate(themes, 1):
                    f.write(f"| {i} | {theme['title']} | {theme['duration']} | {theme['start']} - {theme['end']} |\n")
                f.write(f"\n---\n\n")

                # Detailed descriptions
                f.write(f"## Detailed Theme Descriptions\n\n")
                for i, theme in enumerate(themes, 1):
                    f.write(f"### Theme {i}: {theme['title']}\n\n")
                    f.write(f"**Time Range:** {theme['start']} - {theme['end']} ({theme['duration']})\n\n")
                    f.write(f"**Why this works:** {theme['reason']}\n\n")
                    f.write(f"**Transcript Preview:**\n```\n{theme['text']}\n```\n\n")
                    f.write(f"---\n\n")
            else:
                f.write("No clear themes identified. The video may need manual review.\n")

        _log_msg("Progress: 100%")
        print(f"Created themes file: {themes_path}")

    def _parse_srt_segments(self, srt_path: Path) -> List[Dict]:
        """Parse SRT file to get segments with timing."""
        segments = []
        try:
            with open(srt_path, 'r', encoding='utf-8') as f:
                content = f.read()
        except UnicodeDecodeError:
            with open(srt_path, 'r', encoding='utf-8-sig') as f:
                content = f.read()

        # Split by blocks
        blocks = re.split(r'\n\s*\n', content.strip())
        for block in blocks:
            lines = [l.strip() for l in block.split('\n') if l.strip()]
            if len(lines) >= 2:
                # Line 0: index, Line 1: timestamp, Line 2+: text
                ts_line = lines[1]
                if '-->' in ts_line:
                    times = ts_line.split('-->')
                    start_time = self._parse_timestamp(times[0].strip())
                    end_time = self._parse_timestamp(times[1].strip().split()[0])
                    text = ' '.join(lines[2:]) if len(lines) > 2 else ""
                    segments.append({
                        'start': start_time,
                        'end': end_time,
                        'text': text
                    })
        return segments

    def _parse_timestamp(self, timestamp: str) -> float:
        """Parse SRT timestamp to seconds."""
        # Format: 00:00:00,000
        time_part = timestamp.replace(',', '.')
        h, m, s = time_part.split(':')
        return int(h) * 3600 + int(m) * 60 + float(s)

    def _identify_themes(self, segments: List[Dict], transcript: str) -> List[Dict]:
        """Identify potential themes for shorts from segments."""
        themes = []
        theme_cap = int(settings.get('theme', 'theme_cap', fallback=50))
        min_duration = float(settings.get('theme', 'min_duration', fallback=30))
        max_duration = float(settings.get('theme', 'max_duration', fallback=240))

        # Strategy 1: Find numbered list items (very common in lectures)
        number_patterns = [
            r'(?:number|no\.|#)\s*(\d+)',
            r'the\s+(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)',
            r'(\d+)\s*(?:st|nd|rd|th)\s*(?:point|thing|reason|way|one)',
        ]

        # Strategy 2: Find question patterns
        question_indicators = [
            r'how often',
            r'do you (?:see|know|think|feel)',
            r'what (?:is|was|does|did)',
            r'why (?:is|was|does|did)',
            r'ask yourself'
        ]

        # Strategy 3: Find story/narrative patterns
        story_indicators = [
            r'(?:he|she|they) said',
            r'the story of',
            r'for example',
            r'let me (?:tell|share)',
        ]

        # Strategy 4: Find "reasons why" patterns
        reason_patterns = [
            r'(?:reason|cause).*because',
            r'why.*because',
            r'the reason is',
        ]



        # First pass: identify all potential theme boundaries
        theme_boundaries = []
        for i, seg in enumerate(segments):
            text_lower = seg['text'].lower()
            text = seg['text']

            # Check for numbered list patterns
            for pattern in number_patterns:
                if re.search(pattern, text_lower):
                    theme_boundaries.append((i, 'number', seg))
                    break

            # Check for question patterns
            for pattern in question_indicators:
                if re.search(pattern, text_lower):
                    theme_boundaries.append((i, 'question', seg))
                    break

            # Check for story patterns
            for pattern in story_indicators:
                if re.search(pattern, text_lower):
                    theme_boundaries.append((i, 'story', seg))
                    break

            # Check for reason patterns
            for pattern in reason_patterns:
                if re.search(pattern, text_lower):
                    theme_boundaries.append((i, 'reason', seg))
                    break

            # Check for questions or exclamations
            if '?' in text or '!' in text:
                theme_boundaries.append((i, 'emotion', seg))

        # If we found themes at boundaries, create them
        if len(theme_boundaries) >= 3:
            # Sort boundaries by segment index
            theme_boundaries.sort(key=lambda x: x[0])

            # Create themes from consecutive boundary points
            last_end_idx = 0
            for j in range(len(theme_boundaries) - 1):
                start_idx = theme_boundaries[j][0]
                end_idx = theme_boundaries[j + 1][0]

                # Ensure no overlap: start from last_end_idx if available
                if start_idx < last_end_idx:
                    start_idx = last_end_idx

                # Find natural end point to avoid cutting off mid-sentence
                end_idx = self.find_natural_end_point(segments, end_idx)

                # Combine segments from start_idx to end_idx
                theme_segments = segments[start_idx:end_idx + 1]
                if not theme_segments:
                    continue

                start_time = theme_segments[0]['start']
                end_time = theme_segments[-1]['end']
                duration = end_time - start_time

                if min_duration <= duration <= max_duration:
                    combined_text = ' '.join(s['text'] for s in theme_segments)

                    themes.append({
                        'start': self._format_timestamp(start_time),
                        'end': self._format_timestamp(end_time),
                        'duration': self._format_duration(duration),
                        'text': combined_text[:800],  # Limit text length
                        'type': theme_boundaries[j][1]
                    })

                    # Update last_end_idx to prevent overlap
                    last_end_idx = end_idx + 1

            # Try to get up to theme_cap themes
            themes = themes[:theme_cap]

        # Fallback strategy: if not enough themes found, use sliding window
        if len(themes) < 3:
            themes = []
            window_size = int(60 / (segments[1]['start'] - segments[0]['start']) if len(segments) > 1 else 10)  # ~60 seconds

            for i in range(0, len(segments), window_size):
                end_idx = min(i + window_size, len(segments))

                # Find natural end point
                end_idx = self.find_natural_end_point(segments, end_idx)

                theme_segments = segments[i:end_idx + 1]

                if not theme_segments:
                    continue

                start_time = theme_segments[0]['start']
                end_time = theme_segments[-1]['end']
                duration = end_time - start_time

                if min_duration <= duration <= max_duration:
                    combined_text = ' '.join(s['text'] for s in theme_segments)

                    themes.append({
                        'start': self._format_timestamp(start_time),
                        'end': self._format_timestamp(end_time),
                        'duration': self._format_duration(duration),
                        'text': combined_text[:800],
                        'type': 'window'
                    })

            themes = themes[:int(theme_cap * 0.8)]

        # Add titles and reasons
        for theme in themes:
            theme['title'] = self._generate_theme_title(theme['text'])
            theme['reason'] = self._get_theme_reason(theme['text'])

        return themes[:theme_cap]

    def find_natural_end_point(self, segments: List[Dict], end_idx: int) -> int:
        """
        Find a natural end point for a theme by looking for sentence boundaries.
        Returns the index of the segment where a natural break occurs.
        """
        if not segments or end_idx >= len(segments):
            return min(end_idx, len(segments) - 1) if segments else 0

        # Look backwards from end_idx to find a good stopping point
        # Check up to 10 segments back for a sentence boundary
        max_lookback = min(10, end_idx)

        for i in range(end_idx, max(end_idx - max_lookback, -1), -1):
            if i >= len(segments):
                continue
            text = segments[i].get('text', '')
            # Look for sentence endings
            if text.rstrip().endswith(('.', '!', '?')):
                return i

        # If no good break found, use end_idx as is
        return end_idx

    def _format_timestamp(self, seconds: float) -> str:
        """Format seconds to SRT timestamp."""
        h = int(seconds // 3600)
        m = int((seconds % 3600) // 60)
        s = int(seconds % 60)
        return f"{h:02d}:{m:02d}:{s:02d}"

    def _format_duration(self, seconds: float) -> str:
        """Format duration in human-readable format."""
        m = int(seconds // 60)
        s = int(seconds % 60)
        return f"{m}m {s}s"

    def _generate_theme_title(self, text: str) -> str:
        """Generate a meaningful title for a theme based on its content."""
        text_lower = text.lower()

        # Define topics with their keywords - returns short, catchy titles
        # Order matters: more specific patterns should come first
        topic_patterns = [
            ('The Mizan (Scales of Justice)', ['mizan', 'mawazin', 'wazan', 'scales', 'scale of justice', 'weighed', 'weighing', 'khafifatani', 'thakilatani']),
            ('Why Your Dua Isn\'t Answered', ['dua', 'answered', 'respond', 'accept', 'prayers']),
            ('Self-Reflection: Know Yourself', ['faults', 'critic', 'yourself', 'shortcomings', 'mistakes']),
            ('Grave and Death Reminder', ['grave', 'death', 'died', 'janasah', 'symmetry', 'bury']),
            ('Fearing Hellfire', ['hellfire', 'jahannam', 'fear', 'running', 'fleeing']),
            ('Paradise Requires Effort', ['paradise', 'jannah', 'striving', 'working', 'enter']),
            ('Bridge Between Knowledge and Action', ['knowledge', 'action', 'gap', 'bridge', 'practicing']),
            ('Gratitude for Blessings', ['gratitude', 'blessing', 'thankful', 'enjoy', 'appreciate']),
            ('No Silence in Prayer', ['salah', 'silence', 'prayer', 'tasbih', 'vicar', 'sujood']),
            ('Grave Questioning Explained', ['grave', 'questioning', 'questioned', 'actions', 'accompany']),
            ('Two Angels in the Grave', ['angels', 'munkar', 'nakir', 'malakan', 'come to that person']),
            ('Barzakh is Real and Physical', ['barzakh', 'physical', 'real', 'dimension', 'parallel']),
            ('Imams Warned Against Blind Following', ['imam', 'takleed', 'encouraged', 'evidences', 'shafi', 'malik']),
            ('Mental Person is Forgiven', ['majnu', 'forgiven', 'mental capacity', 'no sin']),
            ('Grave vs Dunya Rulings', ['barzakh', 'rulings', 'dunya', 'apply', 'parallel']),
            ('Hearing Footsteps After Death', ['footsteps', 'relatives', 'walk away', 'dies', 'hears']),
            ('World of the Unseen', ['unseen', 'ghaybi', 'alamul', 'cannot understand']),
            ('No Accountability Without Sanity', ['hisab', 'pen of responsibility', 'lifted', 'wajib']),
            ('Practical Sunnah to Practice', ['sunnah', 'practice', 'act upon', 'introduce', 'neglecting']),
            ('Asking Allah for Paradise', ['jannah', 'naar', 'fire', 'seek refuge', 'allahumma inni']),
            ('Siraat Bridge Over Hell', ['siraat', 'bridge', 'assirat', 'pass over', 'lightning']),
            ('What to Say in Sujood', ['sujood', 'allahumma', 'jannah', 'naar', 'remain silent']),
            ('Do Not Remain Silent in Prayer', ['silent', 'silence', 'taslim', 'remain silent']),
            ('Making Dua for Parents', ['parents', 'dua', 'making', 'father', 'mother']),
            ('Love for the Prophet', ['love the prophet', 'prophet muhammad', 'beloved prophet', 'loving prophet']),
        ]

        # Score each topic based on keyword matches
        best_topic = None
        best_score = 0

        for topic, keywords in topic_patterns:
            score = sum(1 for kw in keywords if kw in text_lower)
            if score > best_score:
                best_score = score
                best_topic = topic

        if best_score >= 1:  # Even 1 match is good enough
            return best_topic

        # Look for question patterns to create engaging titles

        if '?' in text:
            question_parts = text.split('?')
            for q in question_parts[:2]:
                q = q.strip()
                if len(q.split()) >= 4:
                    words = q.split()
                    # Get the key words from the question
                    meaningful_words = []
                    skip_words = {'do', 'you', 'what', 'how', 'why', 'is', 'are', 'the', 'a', 'an', 'of', 'in', 'to', 'for'}
                    for word in words:
                        w = word.lower().strip('?,.!;:')
                        if w and w not in skip_words and len(w) > 3:
                            meaningful_words.append(word)
                    if meaningful_words:
                        title = ' '.join(meaningful_words[:4]).capitalize()
                        return title + '?'

        # Try to extract from explanatory sentences
        explanatory_matches = [
            (r'don\'t ([^.]+)', 'Don\'t {}'),
            (r'never ([^.]+)', 'Never {}'),
            (r'always ([^.]+)', 'Always {}'),
            (r'this shows (?:that )?([^,]+)', 'This Shows: {}'),
        ]

        for pattern, prefix in explanatory_matches:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                phrase = match.group(1).strip()
                # Clean and shorten
                words = phrase.split()
                # Remove starting filler words
                while words and words[0].lower() in ['that', 'the', 'a', 'an', 'it', 'they', 'there', 'is', 'are', 'to', 'for']:
                    words.pop(0)
                if words:
                    short_phrase = ' '.join(words[:5])
                    if prefix:
                        return prefix.format(short_phrase.capitalize())

        # Look for key concept combinations
        if 'allah' in text_lower and 'prophet' in text_lower:
            return "Allah and the Prophet's Guidance"
        if 'hadith' in text_lower or 'evidence' in text_lower:
            return "Based on Authentic Hadith"
        if 'real' in text_lower and 'physical' in text_lower:
            return "The Physical Reality"

        return "Key Islamic Teaching"

    def _clean_sentence_for_title(self, sentence: str) -> str:
        """Clean a sentence to make it suitable as a title."""
        # Remove filler phrases at the beginning
        filler_prefixes = [
            'so', 'now', 'and then', 'then', 'basically',
            'what this means is', 'the thing is', 'for example',
            'so like', 'and', 'or', 'but'
        ]

        sentence = sentence.strip()
        sentence_lower = sentence.lower()

        for prefix in filler_prefixes:
            if sentence_lower.startswith(prefix + ' '):
                sentence = sentence[len(prefix):].strip()
                sentence_lower = sentence.lower()

        # Capitalize first letter
        if sentence:
            sentence = sentence[0].upper() + sentence[1:]

        return sentence

    def _extract_title_from_sentence(self, sentence: str, topic: str) -> str:
        """Extract a concise title from a sentence about a specific topic."""
        # Remove filler phrases at the start
        sentence = sentence.strip()
        prefixes_to_remove = [
            'so,', 'now,', 'and then', 'then,', 'basically,',
            'what this means is', 'the thing is', 'for example'
        ]

        sentence_lower = sentence.lower()
        for prefix in prefixes_to_remove:
            if sentence_lower.startswith(prefix):
                sentence = sentence[len(prefix):].strip()

        # Limit length
        if len(sentence) > 60:
            sentence = sentence[:57] + '...'

        return sentence.capitalize()

    def _get_theme_reason(self, text: str) -> str:
        """Generate a reason for why this theme works as a short."""
        text_lower = text.lower()

        # Check for different engagement factors
        if '?' in text:
            return "Contains a thought-provoking question"
        elif any(word in text_lower for word in ['story', 'imagine', 'believe']):
            return "Narrative that engages viewers emotionally"
        elif any(word in text_lower for word in ['important', 'remember', 'key', 'secret', 'lesson']):
            return "Shares valuable knowledge viewers want to save"
        elif any(word in text_lower for word in ['proof', 'evidence', 'hadith', 'verse']):
            return "Provides scriptural evidence that adds credibility"
        elif any(word in text_lower for word in ['mistake', 'wrong', 'not permitted', 'should not']):
            return "Addresses common misconceptions - high value content"
        elif '!' in text:
            return "Emotional delivery that creates impact"
        elif any(word in text_lower for word in ['so', 'therefore', 'thus', 'this shows']):
            return "Clear logical conclusion that's satisfying"
        elif any(word in text_lower for word in ['allah', 'prophet', 'muhammad', 'god']):
            return "Spiritual content that resonates with the audience"
        else:
            return "Self-contained segment with a clear message"

    def process_video(self, url: str, whisper_model: str = 'base', language: str = None) -> Dict[str, str]:
        """Complete pipeline: download, subtitle, and theme generation."""
        print("=" * 60)
        print("YouTube Shorts Creator - Processing Pipeline")
        print("=" * 60)

        # Step 1: Download
        video_info = self.download_video(url)

        # Step 2: Create info file
        self.create_video_info(video_info)

        # Step 3: Generate subtitles
        self.generate_subtitles(video_info, model_size=whisper_model, language=language)

        # Step 4: Generate themes
        self.generate_themes(video_info, model_size=whisper_model, language=language)

        print("=" * 60)
        print(f"Processing complete! Folder: {video_info['folder']}")
        print("=" * 60)

        return video_info

    def get_video_folder_by_number(self, folder_number: str) -> Optional[Path]:
        """Find a video folder by its number (e.g., '001')."""
        for folder in self.base_dir.iterdir():
            if folder.is_dir() and folder.name.startswith(f"{folder_number}_"):
                # Check if it has a video file
                if any(folder.glob("*.mp4")) or any(folder.glob("*.mkv")) or any(folder.glob("*.webm")):
                    return folder
        return None

    def get_video_file(self, folder: Path) -> Optional[Path]:
        """Get the video file from a folder."""
        for ext in ['*.mp4', '*.mkv', '*.webm']:
            videos = list(folder.glob(ext))
            if videos:
                return videos[0]
        return None

    def parse_themes_file(self, themes_file: Path) -> List[Dict]:
        """Parse themes.md file to extract theme information."""
        if not themes_file.exists():
            raise FileNotFoundError(f"Themes file not found: {themes_file}")

        themes = []
        with open(themes_file, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        i = 0
        while i < len(lines):
            line = lines[i].strip()

            # Look for theme markers: "### Theme N: Title"
            if line.startswith('### Theme'):
                # Extract theme number and title
                match = re.match(r'### Theme (\d+):\s*(.+)', line)
                if match:
                    theme_num = int(match.group(1))
                    title = match.group(2)

                    # Look for time range and type in next few lines
                    i += 1
                    time_range = None
                    is_custom = False
                    while i < len(lines) and not (lines[i].startswith('### Theme') or lines[i].startswith('**Why this works:**')):
                        if '**Time Range:**' in lines[i]:
                            time_match = re.search(r'(\d{2}:\d{2}:\d{2}(?:[.,]\d{3})?)\s*-\s*(\d{2}:\d{2}:\d{2}(?:[.,]\d{3})?)', lines[i])
                            if time_match:
                                time_range = {
                                    'start': time_match.group(1),
                                    'end': time_match.group(2)
                                }
                        if '**Type:** custom' in lines[i]:
                            is_custom = True
                        i += 1

                    if time_range:
                        themes.append({
                            'number': theme_num,
                            'title': title,
                            'start': time_range['start'],
                            'end': time_range['end'],
                            'is_custom': is_custom
                        })
                    continue # Already incremented i in inner loop
            i += 1

        return themes

    def parse_timestamp_to_seconds(self, timestamp: str) -> float:
        """Convert timestamp (HH:MM:SS, MM:SS, or seconds) to seconds, supporting negative values."""
        if not timestamp: return 0.0
        try:
            ts_str = str(timestamp).replace(',', '.')
            is_neg = ts_str.startswith('-')
            if is_neg: ts_str = ts_str[1:]
            
            parts = ts_str.split(':')
            if len(parts) == 3:
                res = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
            elif len(parts) == 2:
                res = int(parts[0]) * 60 + float(parts[1])
            else:
                res = float(parts[0])
                
            return -res if is_neg else res
        except (ValueError, IndexError):
            return 0.0

    def seconds_to_timestamp(self, seconds: float) -> str:
        """Convert seconds to SRT timestamp format (HH:MM:SS,mmm), supporting negative values."""
        is_negative = seconds < 0
        abs_seconds = abs(seconds)
        
        h = int(abs_seconds // 3600)
        m = int((abs_seconds % 3600) // 60)
        s = abs_seconds % 60
        
        ts = f"{h:02d}:{m:02d}:{s:06.3f}".replace('.', ',')
        return f"-{ts}" if is_negative else ts

    def create_trimmed_srt(self, original_srt: Path, start_seconds: float, end_seconds: float, output_path: Path, edits: Dict = None) -> Path:
        """Create a trimmed SRT file with timestamps offset to start from 0.
        Dynamically splits segments and applies edits to perfectly match the UI."""
        segments = self._parse_srt_segments(original_srt)
        folder_path = original_srt.parent
        
        # Load and normalize edits
        if edits is None:
            edits_file = output_path.parent / output_path.name.replace('.srt', '_edits.json')
            if edits_file.exists():
                import json
                try:
                    with open(edits_file, 'r', encoding='utf-8') as f:
                        raw_edits = json.load(f)
                    edits = {}
                    for k, v in raw_edits.items():
                        try:
                            ks, ke = k.split('_')
                            norm_key = f"{ks.replace(',', '.')}_{ke.replace(',', '.')}"
                            edits[norm_key] = v
                        except: edits[k] = v
                except:
                    edits = {}
        else:
            raw_edits = edits
            edits = {}
            for k, v in raw_edits.items():
                try:
                    ks, ke = k.split('_')
                    norm_key = f"{ks.replace(',', '.')}_{ke.replace(',', '.')}"
                    edits[norm_key] = v
                except: edits[k] = v

        # Split segments to match UI BEFORE applying edits
        try:
            wt_file = next(folder_path.glob('*_word_timestamps.json'), None)
            words = []
            if wt_file:
                import json
                with open(wt_file, 'r', encoding='utf-8') as f:
                    words = json.load(f).get('words', [])
            
            from subtitle_renderer import UniversalSubtitleRenderer
            # Get flat settings
            flat_settings = {}
            for section in settings.sections():
                for k, v in settings.items(section):
                    flat_settings[k] = v
            try:
                theme_num = int(output_path.stem.split('_')[1])
                adjust_settings = self.get_theme_adjust_settings(folder_path, theme_num)
                flat_settings.update(adjust_settings)
            except: pass

            renderer = UniversalSubtitleRenderer(str(folder_path), words, flat_settings)
            # renderer splits segments, returning string timestamps with commas
            split_cues = renderer.split_segments_by_max_lines(segments, words)
            
            # Convert back to float dicts
            segments = []
            for cue in split_cues:
                s_val = self._parse_timestamp(cue['start']) if isinstance(cue['start'], str) else cue['start']
                e_val = self._parse_timestamp(cue['end']) if isinstance(cue['end'], str) else cue['end']
                segments.append({'start': s_val, 'end': e_val, 'text': cue['text']})
        except Exception as e:
            print(f"Failed to split segments in create_trimmed_srt: {e}")

        final_segments = []
        used_edit_keys = set()
        
        # 1. Process split segments and apply edits
        for segment in segments:
            orig_start = segment['start']
            orig_end = segment['end']
            text = segment['text'].strip()
            
            is_dup = False
            
            if edits:
                for edit_key, edited_text in edits.items():
                    try:
                        k_start_str, k_end_str = edit_key.split('_')
                        k_start = self._parse_timestamp(k_start_str)
                        k_end = self._parse_timestamp(k_end_str)
                        
                        # Strict float matching (since segments are already split like UI)
                        if abs(orig_start - k_start) < 0.05:
                            if edit_key in used_edit_keys:
                                is_dup = True
                                break
                            
                            text = edited_text
                            orig_start = k_start
                            orig_end = k_end
                            used_edit_keys.add(edit_key)
                            break
                    except: continue
            
            if is_dup: continue
            
            # Strict logic: Only include segments that overlap with the active theme range (NO BUFFER)
            is_in_range = orig_end > start_seconds and orig_start < end_seconds
            if is_in_range:
                final_segments.append({
                    'start': orig_start,
                    'end': orig_end,
                    'text': text
                })

        # 2. Inject orphaned edits as new segments
        if edits:
            for key, text in edits.items():
                if key not in used_edit_keys:
                    try:
                        start_str, end_str = key.split('_')
                        e_start = self._parse_timestamp(start_str)
                        e_end = self._parse_timestamp(end_str)
                        
                        # Only inject if it overlaps with the active theme range
                        if e_end > start_seconds and e_start < end_seconds:
                            final_segments.append({
                                'start': e_start,
                                'end': e_end,
                                'text': text.strip()
                            })
                            used_edit_keys.add(key)
                    except: continue

        final_segments.sort(key=lambda x: x['start'])

        with open(output_path, 'w', encoding='utf-8') as f:
            for i, segment in enumerate(final_segments, start=1):
                # Adjust timestamps relative to theme start
                # CLAMP TO RANGE for clean output and accurate duration
                seg_start = max(0.0, segment['start'] - start_seconds)
                seg_end = min(end_seconds - start_seconds, segment['end'] - start_seconds)

                # Skip if the segment is now zero-length or invalid
                if seg_end <= seg_start:
                    continue

                start_ts = self.seconds_to_timestamp(seg_start)
                end_ts = self.seconds_to_timestamp(seg_end)
                f.write(f"{i}\n{start_ts} --> {end_ts}\n{segment['text']}\n\n")

        return output_path

    def get_theme_adjust_settings(self, folder_path: Path, theme_number: int) -> Dict:
        """Read theme adjustment settings from theme_XXX_adjust.md."""
        adjust_file = folder_path / 'shorts' / f'theme_{theme_number:03d}_adjust.md'
        
        # Default settings
        res = {
            'subtitle_position': 'bottom',
            'subtitle_left': None,
            'subtitle_top': None,
            'subtitle_h_align': 'center',
            'subtitle_v_align': 'bottom',
            'subtitle_bold': False,
            'karaoke_enabled': True,
            'has_adjustments': False,
            # Title styling defaults
            'show_title': True,
            'title_font_size': None,
            'title_bg_type': 'gradient',
            'title_text_color': '#00ff9d',
            'title_font_weight': 800,
            'title_outline_width': 0,
            'title_outline_color': '#000000',
            'title_all_caps': True
        }
        
        if adjust_file.exists():
            res['has_adjustments'] = True
            with open(adjust_file, 'r', encoding='utf-8') as f:
                content = f.read()
                
            # Extract subtitle position

            pos_match = re.search(r'\*\*subtitle_position:\*\*\s*(\w+)', content)
            if pos_match: res['subtitle_position'] = pos_match.group(1)
                
            # Extract custom coordinates if they exist
            left_match = re.search(r'\*\*subtitle_left:\*\*\s*(\d+)', content)
            if left_match: res['subtitle_left'] = int(left_match.group(1))
                
            top_match = re.search(r'\*\*subtitle_top:\*\*\s*(\d+)', content)
            if top_match: res['subtitle_top'] = int(top_match.group(1))
                
            h_align_match = re.search(r'\*\*subtitle_h_align:\*\*\s*(\w+)', content)
            if h_align_match: res['subtitle_h_align'] = h_align_match.group(1)
                
            v_align_match = re.search(r'\*\*subtitle_v_align:\*\*\s*(\w+)', content)
            if v_align_match: res['subtitle_v_align'] = v_align_match.group(1)

            # Additional styling fields
            font_size_match = re.search(r'\*\*subtitle_font_size:\*\*\s*(\d+)', content)
            if font_size_match: res['fontSize'] = int(font_size_match.group(1))
            
            primary_color_match = re.search(r'\*\*subtitle_primary_color:\*\*\s*(#[0-9a-fA-F]+)', content)
            if primary_color_match: res['primaryColor'] = primary_color_match.group(1)
            
            bg_color_match = re.search(r'\*\*subtitle_bg_color:\*\*\s*(#[0-9a-fA-F]+)', content)
            if bg_color_match: res['bgColor'] = bg_color_match.group(1)
            
            bg_opacity_match = re.search(r'\*\*subtitle_bg_opacity:\*\*\s*([0-9.]+)', content)
            if bg_opacity_match:
                # Handle both 0-100 and 0-1 formats
                val = float(bg_opacity_match.group(1))
                res['bgOpacity'] = val / 100.0 if val > 1.0 else val
            
            font_name_match = re.search(r'\*\*subtitle_font_name:\*\*\s*(.+)', content)
            if font_name_match: res['fontName'] = font_name_match.group(1).strip()

            subtitle_bold_match = re.search(r'\*\*subtitle_bold:\*\*\s*(true|false)', content)
            if subtitle_bold_match: res['subtitle_bold'] = subtitle_bold_match.group(1) == 'true'

            karaoke_match = re.search(r'\*\*karaoke_highlighting:\*\*\s*(true|false)', content)
            if karaoke_match: res['karaoke_enabled'] = karaoke_match.group(1) == 'true'

            # Title styling fields
            tfs_match = re.search(r'\*\*title_font_size:\*\*\s*(\d+)', content)
            if tfs_match: res['title_font_size'] = int(tfs_match.group(1))
            
            tbt_match = re.search(r'\*\*title_bg_type:\*\*\s*(\w+)', content)
            if tbt_match: res['title_bg_type'] = tbt_match.group(1)
            
            ttc_match = re.search(r'\*\*title_text_color:\*\*\s*(#[0-9a-fA-F]+)', content)
            if ttc_match: res['title_text_color'] = ttc_match.group(1)
            
            tfw_match = re.search(r'\*\*title_font_weight:\*\*\s*(\d+)', content)
            if tfw_match: res['title_font_weight'] = int(tfw_match.group(1))
            
            tow_match = re.search(r'\*\*title_outline_width:\*\*\s*([0-9.]+)', content)
            if tow_match: res['title_outline_width'] = float(tow_match.group(1))
            
            toc_match = re.search(r'\*\*title_outline_color:\*\*\s*(#[0-9a-fA-F]+)', content)
            if toc_match: res['title_outline_color'] = toc_match.group(1)
            
            tac_match = re.search(r'\*\*title_all_caps:\*\*\s*(true|false)', content)
            if tac_match: res['title_all_caps'] = tac_match.group(1) == 'true'

            st_match = re.search(r'\*\*show_title:\*\*\s*(true|false)', content)
            if st_match: res['show_title'] = st_match.group(1) == 'true'
                
        return res

    def create_short(self, video_path: Path, theme: Dict, output_dir: Path, srt_path: Path, progress_callback=None) -> str:
        """Create a short video clip using ffmpeg with 9:16 aspect ratio and burnt-in subtitles."""
        output_file = output_dir / f"theme_{theme['number']:03d}_{theme['title'][:30].replace(' ', '_')}.mp4"

        # Convert timestamps to seconds
        start_seconds = self.parse_timestamp_to_seconds(theme['start'])
        end_seconds = self.parse_timestamp_to_seconds(theme['end'])
        duration = end_seconds - start_seconds

        print(f"  Creating: {output_file.name}")
        print(f"    Time range: {theme['start']} - {theme['end']} ({duration:.1f}s)")
        print(f"    Aspect ratio: 9:16 (1080x1920)")

        # Create trimmed SRT file with adjusted timestamps for the clip
        trimmed_srt_name = f"theme_{theme['number']:03d}.srt"
        trimmed_srt_path = output_dir / trimmed_srt_name
        self.create_trimmed_srt(srt_path, start_seconds, end_seconds, trimmed_srt_path)
        print(f"    Created trimmed subtitles: {trimmed_srt_name}")

        # Check for adjustment settings
        folder_path = output_dir.parent
        adjust_settings = self.get_theme_adjust_settings(folder_path, int(theme['number']))
        
        # Use the UniversalSubtitleRenderer (server-side) for better quality and consistency
        # Fallback to FFmpeg filter only if renderer fails
        print(f"    Using UniversalSubtitleRenderer for high-quality subtitles...")
        
        # Get word timestamps
        word_timestamps_file = None
        for file in folder_path.glob('*_word_timestamps.json'):
            word_timestamps_file = file
            break
        
        # Load highlight style if karaoke is enabled
        karaoke_style = {}
        if adjust_settings.get('karaoke_enabled', True):
            style_file = folder_path / 'highlight_style.json'
            if style_file.exists():
                try:
                    with open(style_file, 'r', encoding='utf-8') as f:
                        karaoke_style = json.load(f)
                except: pass

        # Setup renderer settings
        render_settings = {
            'mode': karaoke_style.get('karaoke_mode', 'normal') if adjust_settings.get('karaoke_enabled', True) else 'standard',
            'effect_type': karaoke_style.get('effectType', 'none'),
            'auto_emoji': karaoke_style.get('autoEmoji', False),
            'keyword_scaling': karaoke_style.get('keywordScaling', False),
            'fontSize': adjust_settings.get('fontSize', 48 * 2), # Use saved size or default
            'fontName': adjust_settings.get('fontName', 'Avenir Black'),
            'textColor': karaoke_style.get('textColor', '#ffff00'),
            'primaryColor': adjust_settings.get('primaryColor', '#ffffff'),
            'pastColor': karaoke_style.get('past_color', '#808080'),
            'outlineColor': '#000000',
            'bgColor': adjust_settings.get('bgColor', '#000000'),
            'bgOpacity': adjust_settings.get('bgOpacity', 0.63),
            'glowColor': karaoke_style.get('glowColor', '#ffff00'),
            'glowBlur': int(karaoke_style.get('glowBlur', 0)),
            'font_weight': 'bold' if adjust_settings.get('subtitle_bold', False) else 'normal',
            'subtitle_position': adjust_settings.get('subtitle_position', 'bottom'),
            'subtitle_left': adjust_settings.get('subtitle_left'),
            'subtitle_top': adjust_settings.get('subtitle_top'),
            'subtitle_h_align': adjust_settings.get('subtitle_h_align', 'center'),
            'subtitle_v_align': adjust_settings.get('subtitle_v_align', 'bottom'),
            # Title styling
            'title': theme.get('title', 'Theme Title'),
            'show_title': adjust_settings.get('show_title', True),
            'title_font_size': adjust_settings.get('title_font_size'),
            'title_bg_type': adjust_settings.get('title_bg_type', 'gradient'),
            'title_text_color': adjust_settings.get('title_text_color', '#00ff9d'),
            'title_font_weight': adjust_settings.get('title_font_weight', 800),
            'title_outline_width': adjust_settings.get('title_outline_width', 0),
            'title_outline_color': adjust_settings.get('title_outline_color', '#000000'),
            'title_all_caps': adjust_settings.get('title_all_caps', True)
        }

        # Extract audio levels for reactive effects if needed
        if render_settings.get('effect_type') == 'volume_shake':
            try:
                import tempfile
                import wave
                import numpy as np
                
                with tempfile.TemporaryDirectory() as tmp_dir:
                    audio_tmp = Path(tmp_dir) / "audio.wav"
                    cmd = [
                        'ffmpeg', '-y', '-ss', str(start_seconds), '-i', str(video_path),
                        '-t', str(end_seconds - start_seconds), '-vn', '-acodec', 'pcm_s16le',
                        '-ar', '16000', '-ac', '1', str(audio_tmp)
                    ]
                    subprocess.run(cmd, capture_output=True, check=True)
                    
                    if audio_tmp.exists():
                        with wave.open(str(audio_tmp), 'rb') as wav:
                            n_frames = wav.getnframes()
                            data = wav.readframes(n_frames)
                            audio = np.frombuffer(data, dtype=np.int16).astype(np.float32)
                            
                        window_size = int(16000 * 0.1) # 100ms
                        levels = []
                        for i in range(0, len(audio), window_size):
                            window = audio[i:i+window_size]
                            if len(window) == 0: continue
                            rms = np.sqrt(np.mean(window**2))
                            levels.append(float(rms))
                            
                        if levels:
                            max_l = max(levels)
                            if max_l > 0:
                                render_settings['audio_levels'] = [l / max_l for l in levels]
            except Exception as ae:
                print(f"    ⚠️ Failed to extract audio levels: {ae}")

        from subtitle_renderer import render_canvas_karaoke_video
        import logging
        logger = logging.getLogger('server.py') # Try to get the existing server logger
        
        success = False
        if word_timestamps_file:
            logger.info(f"    DEBUG: Calling render_canvas_karaoke_video...")
            success = render_canvas_karaoke_video(
                str(video_path),
                str(word_timestamps_file),
                str(trimmed_srt_path),
                str(output_file),
                start_seconds,
                end_seconds,
                render_settings,
                progress_callback=lambda p, s, m: progress_callback(f"Progress: {int(p)}% {m}") if progress_callback else None
            )
            logger.info(f"    DEBUG: render_canvas_karaoke_video success={success}")
        else:
            logger.info(f"    DEBUG: word_timestamps_file NOT FOUND in {folder_path}")
        
        if success:
            logger.info(f"    DEBUG: Returning output_file={output_file}")
            return str(output_file)
        else:
            logger.warning("    ✗ UniversalSubtitleRenderer failed or word timestamps missing, falling back to FFmpeg burn-in.")

        # Prepare output path for clean cut (if renderer failed)
        video_name = f"theme_{theme['number']:03d}_{self.sanitize_title(theme['title'])}.mp4"
        
        # We'll first create a "clean" cut of the video (trimmed segment)
        # The actual burning of subtitles will be handled by the Canvas renderer (WASM or Server-side)
        
        width = settings.get('video', 'resolution_width')
        height = settings.get('video', 'resolution_height')
        codec = settings.get('video', 'codec')
        preset = settings.get('video', 'preset')
        crf = settings.get('video', 'crf')

        # ROBUST PATH HANDLING: Use symlinks in a temp directory to avoid escaping hell
        import tempfile
        import shutil
        import os
        
        production_tmp_dir = Path(tempfile.mkdtemp(prefix='short_prod_'))
        
        try:
            # Create safe symlinks for inputs
            safe_video_link = production_tmp_dir / "input_video.mp4"
            os.symlink(video_path.absolute(), safe_video_link)
            
            # Temporary output path
            safe_output_path = production_tmp_dir / "output.mp4"
            
            # Simple trim filter with scale/crop to vertical + subtitles burn-in
            # We use the trimmed SRT we created earlier
            safe_srt_link = production_tmp_dir / "subtitles.srt"
            os.symlink(trimmed_srt_path.absolute(), safe_srt_link)
            
            # Subtitles filter needs careful path escaping
            # Using absolute path for the subtitles filter
            abs_srt_path = safe_srt_link.absolute()
            vf_filter = f"scale={width}:{height}:force_original_aspect_ratio=increase,crop={width}:{height}:(iw-ow)/2:(ih-oh)/2,subtitles='{abs_srt_path}'"

            # Try NVIDIA hardware acceleration first
            gpu_cmd = [
                'ffmpeg',
                '-ss', str(start_seconds),
                '-i', str(safe_video_link),
                '-t', str(duration),
                '-vf', vf_filter,
                '-c:v', 'h264_nvenc',
                '-preset', 'p4',
                '-cq', '23',
                '-c:a', 'aac',
                '-b:a', '128k',
                '-movflags', '+faststart',
                '-y',
                str(safe_output_path)
            ]

            # Standard CPU command fallback
            cpu_cmd = [
                'ffmpeg',
                '-ss', str(start_seconds),
                '-i', str(safe_video_link),
                '-t', str(duration),
                '-vf', vf_filter,
                '-c:v', codec,
                '-preset', preset,
                '-crf', crf,
                '-c:a', 'aac',
                '-b:a', '128k',
                '-movflags', '+faststart',
                '-y',
                str(safe_output_path)
            ]

            def run_ffmpeg(command, description):
                print(f"    Running FFmpeg ({description})...")
                stderr_lines = []
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    stdin=subprocess.DEVNULL,
                    universal_newlines=True,
                    bufsize=1
                )
                
                last_progress = 0
                import time
                while True:
                    line = process.stderr.readline()
                    if not line:
                        if process.poll() is not None: break
                        time.sleep(0.05)
                        continue
                    line = line.strip()
                    stderr_lines.append(line)
                    if 'time=' in line and 'frame=' in line:
                        try:
                            time_match = line.split('time=')[1].split()[0]
                            parts = time_match.split(':')
                            if len(parts) == 3:
                                curr = int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2].split('.')[0])
                                if duration > 0:
                                    percent = min(100, int((curr / duration) * 100))
                                    if percent >= last_progress + 5 or percent == 100:
                                        last_progress = percent
                                        if progress_callback: progress_callback(f"Progress: {percent}%")
                        except: pass
                
                return_code = process.wait()
                return return_code, stderr_lines

            try:
                ret_code, gpu_stderr = run_ffmpeg(gpu_cmd, "NVIDIA GPU")
                if ret_code != 0:
                    print(f"    ✗ GPU failed (code {ret_code}).")
                    err_snippet = "\n".join(gpu_stderr[-10:])
                    print(f"    Error snippet: {err_snippet}")
                    
                    ret_code, cpu_stderr = run_ffmpeg(cpu_cmd, "CPU")
                    if ret_code != 0:
                        print(f"    ✗ CPU failed (code {ret_code}).")
                        err_snippet = "\n".join(cpu_stderr[-10:])
                        print(f"    Final error snippet: {err_snippet}")
                        return None

                # SUCCESS! Move the output to the final destination
                if safe_output_path.exists():
                    shutil.move(str(safe_output_path), str(output_file))
                    print(f"    ✓ Created: {output_file.name}")
                    return str(output_file)
                else:
                    print(f"    ✗ FFmpeg finished but output file missing")
                    return None
                    
            except Exception as e:
                print(f"    ✗ System error during FFmpeg: {e}")
                return None
                
        except Exception as e:
            print(f"    ✗ Failed: {e}")
            import traceback
            traceback.print_exc()
            return None
        finally:
            # Clean up the temporary production directory
            shutil.rmtree(production_tmp_dir, ignore_errors=True)

    def create_shorts(self, folder_number: str, theme_numbers: str = None, progress_callback=None, cancel_check=None) -> None:
        """Create short video clips based on themes."""
        def _log_msg(msg):
            if progress_callback:
                progress_callback(msg)
            else:
                print(f"[NO_CALLBACK] {msg}")

        _log_msg("=" * 60)
        _log_msg("Creating shorts...")
        _log_msg("Progress: 0%")

        # Find the video folder
        folder = self.get_video_folder_by_number(folder_number)
        if not folder:
            _log_msg(f"Error: Video folder '{folder_number}_' not found")
            return

        _log_msg(f"Video folder: {folder.name}")

        # Get the video file
        video_path = self.get_video_file(folder)
        if not video_path:
            _log_msg(f"Error: No video file found in {folder}")
            return

        _log_msg(f"Video file: {video_path.name}")

        # Parse themes file
        themes_file = folder / 'themes.md'
        if not themes_file.exists():
            _log_msg(f"Error: themes.md not found in {folder}")
            _log_msg("Please run the script on this video first to generate themes.")
            return

        themes = self.parse_themes_file(themes_file)
        _log_msg(f"Found {len(themes)} themes")

        # Check for adjusted theme files and update themes with adjusted values
        for theme in themes:
            adjust_file = folder / 'shorts' / f"theme_{theme['number']:03d}_adjust.md"
            theme['adjust_file'] = adjust_file  # Store path for later use
            if adjust_file.exists():
                try:
                    with open(adjust_file, 'r', encoding='utf-8') as f:
                        content = f.read()
                    # Parse adjusted values

                    title_match = re.search(r'\*\*Title:\*\*\s*(.+?)(?:\n\n|\n\*)', content)
                    time_match = re.search(r'\*\*Time Range:\*\*\s*(\d{2}:\d{2}:\d{2})\s*-\s*(\d{2}:\d{2}:\d{2})', content)
                    if title_match:
                        theme['title'] = title_match.group(1).strip()
                    if time_match:
                        theme['start'] = time_match.group(1)
                        theme['end'] = time_match.group(2)
                    theme['adjusted'] = True
                    _log_msg(f"  Theme {theme['number']}: Using adjusted values from adjust file")
                except Exception as e:
                    _log_msg(f"  Warning: Could not read adjust file for theme {theme['number']}: {e}")

        # Determine which themes to create
        if theme_numbers == 'all':
            selected_themes = themes
        else:
            # Parse comma-separated theme numbers
            try:
                requested_nums = [int(n.strip()) for n in theme_numbers.split(',')]
                selected_themes = [t for t in themes if t['number'] in requested_nums]

                if not selected_themes:
                    _log_msg(f"Error: No matching themes found for numbers: {theme_numbers}")
                    return

                # Check for requested themes that don't exist
                found_nums = {t['number'] for t in selected_themes}
                missing_nums = set(requested_nums) - found_nums
                if missing_nums:
                    _log_msg(f"Warning: Theme(s) {sorted(missing_nums)} not found")
            except ValueError:
                _log_msg(f"Error: Invalid theme numbers format: {theme_numbers}")
                _log_msg("Use comma-separated numbers (e.g., '1,2,5') or 'all'")
                return

        total_themes = len(selected_themes)
        _log_msg(f"Creating {total_themes} short(s)...")

        # Create output directory for shorts
        shorts_dir = folder / 'shorts'
        shorts_dir.mkdir(exist_ok=True)

        # Find the original SRT subtitle file (fallback if no adjusted subs exist)
        original_srt_path = None
        for ext in ['*.srt']:
            srt_files = list(folder.glob(ext))
            if srt_files:
                original_srt_path = srt_files[0]
                break

        if original_srt_path:
            _log_msg(f"Original subtitles: {original_srt_path.name}")
        else:
            _log_msg("Warning: No SRT subtitle file found in folder")

        shorts_dir = folder / 'shorts'
        shorts_dir.mkdir(exist_ok=True)

        # Create each short
        successful = 0
        for idx, theme in enumerate(selected_themes):
            # Check for cancellation
            if cancel_check and cancel_check():
                _log_msg("Task cancelled by user")
                return

            theme_num = theme['number']
            theme_title = theme['title'][:50]

            _log_msg(f"Short {idx + 1}/{total_themes}: Theme {theme_num} - {theme_title}...")

            # Use the original SRT file (already set in srt_path_for_theme above)
            srt_path_for_theme = original_srt_path
            if not srt_path_for_theme:
                _log_msg(f"  Warning: No SRT file found for theme {theme_num}")

            # Create wrapper callback that adds overall progress
            def make_progress_callback(current_idx, total):
                def callback(msg):
                    if progress_callback:
                        # Check if message contains progress percentage

                        match = re.search(r'Progress:\s*(\d+)%', msg)
                        if match:
                            short_progress = int(match.group(1))
                            # Calculate overall progress:
                            # (completed shorts * 100) + (current short progress)
                            overall_progress = int(((current_idx * 100) + short_progress) / total)
                            # Clamp to 100
                            overall_progress = min(100, overall_progress)
                            # Show both which short and overall progress
                            result = f"Progress: {overall_progress}% ({current_idx + 1}/{total} done)"
                            # Don't print here - it gets captured and causes issues!
                            progress_callback(result)
                        else:
                            # Forward other messages as-is
                            progress_callback(msg)
                return callback

            result = self.create_short(
                video_path, theme, shorts_dir, srt_path_for_theme,
                progress_callback=make_progress_callback(idx, total_themes)
            )
            if result:
                successful += 1
                _log_msg(f"  ✓ Short created successfully")
            else:
                _log_msg(f"  ✗ Failed to create short")

        _log_msg("Progress: 100% (complete)")
        _log_msg(f"Created {successful}/{total_themes} shorts in: {shorts_dir}")


def main():
    """Main entry point."""
    # Reload settings to get latest values
    global settings
    settings = load_settings()

    parser = argparse.ArgumentParser(
        description='Automatic YouTube Shorts Creation App'
    )
    parser.add_argument('input', help='YouTube video URL, path to local video file, or video folder number (e.g., 001)')
    parser.add_argument(
        '--model',
        choices=['tiny', 'base', 'small', 'medium', 'large'],
        default=settings.get('whisper', 'model'),
        help=f'Whisper model size (default: {settings.get("whisper", "model")})'
    )
    parser.add_argument(
        '--output-dir',
        default=settings.get('video', 'output_dir'),
        help=f'Base directory for downloaded videos (default: {settings.get("video", "output_dir")})'
    )
    parser.add_argument(
        '--language',
        default=settings.get('whisper', 'language'),
        help=f'Whisper language code (default: {settings.get("whisper", "language")})'
    )
    parser.add_argument(
        '--theme',
        type=str,
        help='Create shorts for specific theme(s). Use comma-separated numbers (e.g., "1,2,5") or "all"'
    )
    parser.add_argument(
        '--regenerate-themes-only',
        action='store_true',
        help='Only regenerate themes.md from existing subtitles (skip transcription)'
    )

    args = parser.parse_args()

    creator = YouTubeShortsCreator(base_dir=args.output_dir)

    # Mode 1: Create shorts from existing video
    if args.theme:
        # Check if input is a folder number (e.g., "001", "002", etc.)
        if re.match(r'^\d{1,3}$', args.input):
            creator.create_shorts(args.input, args.theme)
        else:
            print("Error: When using --theme, the input must be a video folder number (e.g., '001')")
            print("Example: python shorts_creator.py 001 --theme=2")
        return

    # Mode 2: Process a new video (URL or local file) or regenerate themes
    # Check if regenerating themes only
    if args.regenerate_themes_only:
        # Input should be an existing folder number
        if re.match(r'^\d{1,3}$', args.input):
            matching_folders = list(Path(args.output_dir).glob(f"{args.input.zfill(3)}_*"))

            if not matching_folders:
                print(f"Error: Folder {args.input} not found")
                return

            folder = matching_folders[0]
            # Find the video file in the folder
            video_files = list(folder.glob('*.mp4')) + list(folder.glob('*.mkv')) + list(folder.glob('*.webm'))
            if not video_files:
                print(f"Error: No video file found in {folder}")
                return

            video_path = video_files[0]

            # Check if subtitle file exists
            srt_file = folder / f"{video_path.stem}.srt"
            if not srt_file.exists():
                print(f"⚠ No subtitle file found: {srt_file.name}")
                response = input("Do you want to generate subtitles now? (y/n): ").strip().lower()
                if response == 'y':
                    video_info = {
                        'title': folder.name.split('_', 1)[1] if '_' in folder.name else folder.name,
                        'url': 'Existing video',
                        'folder': str(folder),
                        'folder_number': args.input,
                        'video_path': str(video_path),
                        'is_local': True
                    }
                    print(f"Generating subtitles for: {video_path.name}")
                    creator.generate_subtitles(video_info, model_size=args.model, language=args.language)
                else:
                    print("Skipping. Cannot generate themes without subtitles.")
                    return

            video_info = {
                'title': folder.name.split('_', 1)[1] if '_' in folder.name else folder.name,
                'url': 'Existing video',
                'folder': str(folder),
                'folder_number': args.input,
                'video_path': str(video_path),
                'is_local': True
            }

            print(f"Regenerating themes for: {folder.name}")

            # Initialize AI generator
            ai_generator = None
            try:
                from ai_theme_generator import AIThemeGenerator
                ai_generator = AIThemeGenerator()
                if ai_generator.is_available():
                    print(f"✓ AI enabled: Using {ai_generator.model} for theme identification")
                else:
                    ai_generator = None
            except ImportError:
                pass

            creator.generate_themes(video_info, ai_generator=ai_generator, model_size=args.model, language=args.language)
            print("=" * 60)
            print(f"Themes regenerated! Folder: {folder}")
            print("=" * 60)
            return
        else:
            print("Error: --regenerate-themes-only requires a folder number (e.g., '001')")
            return

    # Initialize AI generator (default)
    ai_generator = None
    try:
        from ai_theme_generator import AIThemeGenerator
        ai_generator = AIThemeGenerator()
        if ai_generator.is_available():
            print(f"✓ AI enabled: Using {ai_generator.model} for theme identification")
        else:
            print("⚠ AI not available. Using pattern-based theme identification instead.")
            ai_generator = None
    except ImportError:
        print("⚠ AI module not found. Using pattern-based theme identification instead.")
        ai_generator = None

    # Auto-detect if input is a URL or local file
    input_lower = args.input.lower()
    is_url = (
        args.input.startswith(('http://', 'https://')) or
        args.input.startswith('www.') or
        'youtube.com/' in input_lower or
        'youtu.be/' in input_lower
    )

    if is_url:
        # Download from YouTube
        # Add https:// if missing for URLs starting with www or youtube.com
        if args.input.startswith('www.'):
            args.input = 'https://' + args.input
        elif not args.input.startswith(('http://', 'https://')):
            args.input = 'https://' + args.input
        print(f"Detected URL: {args.input}")
        video_info = creator.download_video(args.input)
    else:
        # Process local video file
        print(f"Detected local file: {args.input}")
        video_info = creator.process_local_video(args.input)

    # Create info file
    creator.create_video_info(video_info)

    # Generate subtitles
    creator.generate_subtitles(video_info, model_size=args.model, language=args.language)

    # Generate themes (with AI if enabled)
    creator.generate_themes(video_info, ai_generator=ai_generator, model_size=args.model, language=args.language)

    print("=" * 60)
    print(f"Processing complete! Folder: {video_info['folder']}")
    print("=" * 60)


if __name__ == '__main__':
    main()
