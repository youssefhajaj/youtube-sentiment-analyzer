"""Multilingual sentiment analysis with support for Arabic, Darija, French, and English."""

import os
from typing import Optional
from dataclasses import dataclass
from enum import Enum
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
from langdetect import detect, DetectorFactory
from dotenv import load_dotenv

# Make language detection deterministic
DetectorFactory.seed = 0

load_dotenv()


class SentimentLabel(str, Enum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class Language(str, Enum):
    ARABIC = "ar"
    DARIJA = "ary"  # Moroccan Arabic
    FRENCH = "fr"
    ENGLISH = "en"
    UNKNOWN = "unknown"


@dataclass
class SentimentResult:
    """Result of sentiment analysis for a single text."""
    text: str
    sentiment: SentimentLabel
    confidence: float
    language: Language

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "sentiment": self.sentiment.value,
            "confidence": round(self.confidence, 4),
            "language": self.language.value,
        }


class MultilingualSentimentAnalyzer:
    """
    Multilingual sentiment analyzer supporting Arabic, Darija, French, and English.

    Uses multiple models:
    - CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment for Arabic/Darija
    - nlptown/bert-base-multilingual-uncased-sentiment for multilingual (FR/EN)
    """

    # Model configurations
    ARABIC_MODEL = "CAMeL-Lab/bert-base-arabic-camelbert-mix-sentiment"
    MULTILINGUAL_MODEL = "nlptown/bert-base-multilingual-uncased-sentiment"
    DARIJA_MODEL = "SI2M-Lab/DarijaBERT"  # Base model, we'll fine-tune if needed

    def __init__(self, device: Optional[str] = None, hf_token: Optional[str] = None):
        """
        Initialize the sentiment analyzer.

        Args:
            device: Device to run models on ('cuda', 'cpu', or None for auto)
            hf_token: Hugging Face API token for private models
        """
        self.hf_token = hf_token or os.getenv("HF_TOKEN")

        # Auto-detect device with GPU memory check
        if device is None:
            if torch.cuda.is_available():
                try:
                    # Check if GPU has enough free memory (at least 1GB)
                    free_memory = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated(0)
                    if free_memory > 1e9:  # 1GB
                        self.device = "cuda"
                    else:
                        print("GPU memory low, using CPU instead")
                        self.device = "cpu"
                except Exception:
                    self.device = "cpu"
            else:
                self.device = "cpu"
        else:
            self.device = device

        print(f"Sentiment Analyzer using device: {self.device}")

        # Lazy loading of models
        self._arabic_pipeline = None
        self._multilingual_pipeline = None
        self._device_num = 0 if self.device == "cuda" else -1

    def _load_pipeline_with_fallback(self, model_name: str, model_type: str):
        """Load a pipeline with automatic CPU fallback on CUDA errors."""
        device_num = self._device_num
        try:
            print(f"Loading {model_type} model on {'GPU' if device_num == 0 else 'CPU'}...")
            return pipeline(
                "sentiment-analysis",
                model=model_name,
                device=device_num,
                token=self.hf_token,
            )
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            if device_num == 0:
                print(f"GPU error: {e}. Falling back to CPU...")
                self._device_num = -1  # Switch to CPU for future loads
                return pipeline(
                    "sentiment-analysis",
                    model=model_name,
                    device=-1,
                    token=self.hf_token,
                )
            raise

    @property
    def arabic_pipeline(self):
        """Lazy load Arabic sentiment model."""
        if self._arabic_pipeline is None:
            self._arabic_pipeline = self._load_pipeline_with_fallback(
                self.ARABIC_MODEL, "Arabic sentiment"
            )
        return self._arabic_pipeline

    @property
    def multilingual_pipeline(self):
        """Lazy load multilingual sentiment model."""
        if self._multilingual_pipeline is None:
            self._multilingual_pipeline = self._load_pipeline_with_fallback(
                self.MULTILINGUAL_MODEL, "Multilingual sentiment"
            )
        return self._multilingual_pipeline

    def detect_language(self, text: str) -> Language:
        """
        Detect the language of the text.

        Special handling for Darija which often mixes Arabic script with French/English.
        """
        if not text or len(text.strip()) < 3:
            return Language.UNKNOWN

        try:
            # Check for Arabic script
            arabic_chars = sum(1 for c in text if '\u0600' <= c <= '\u06FF')
            total_alpha = sum(1 for c in text if c.isalpha())

            if total_alpha == 0:
                return Language.UNKNOWN

            arabic_ratio = arabic_chars / total_alpha

            # If mostly Arabic script
            if arabic_ratio > 0.5:
                # Check for Darija indicators
                darija_words = ['واش', 'كيفاش', 'علاش', 'فين', 'شنو', 'هاد', 'ديال', 'مزيان', 'بزاف', 'والو']
                text_lower = text.lower()
                if any(word in text for word in darija_words):
                    return Language.DARIJA
                return Language.ARABIC

            # Use langdetect for Latin script
            detected = detect(text)
            if detected == "ar":
                return Language.ARABIC
            elif detected == "fr":
                return Language.FRENCH
            elif detected in ["en", "en-US", "en-GB"]:
                return Language.ENGLISH
            else:
                # Default to English for other Latin-script languages
                return Language.ENGLISH

        except Exception:
            # Default to Arabic if we can't detect (safer for our use case)
            return Language.UNKNOWN

    def _map_arabic_label(self, label: str) -> SentimentLabel:
        """Map Arabic model labels to standard sentiment labels."""
        label_lower = label.lower()
        if "positive" in label_lower or "pos" in label_lower:
            return SentimentLabel.POSITIVE
        elif "negative" in label_lower or "neg" in label_lower:
            return SentimentLabel.NEGATIVE
        else:
            return SentimentLabel.NEUTRAL

    def _map_multilingual_label(self, label: str) -> SentimentLabel:
        """
        Map multilingual model labels (1-5 stars) to sentiment.

        1-2 stars = negative
        3 stars = neutral
        4-5 stars = positive
        """
        try:
            stars = int(label.split()[0])
            if stars <= 2:
                return SentimentLabel.NEGATIVE
            elif stars == 3:
                return SentimentLabel.NEUTRAL
            else:
                return SentimentLabel.POSITIVE
        except (ValueError, IndexError):
            return SentimentLabel.NEUTRAL

    def analyze_text(self, text: str) -> SentimentResult:
        """
        Analyze sentiment of a single text.

        Args:
            text: The text to analyze

        Returns:
            SentimentResult with sentiment label, confidence, and detected language
        """
        if not text or len(text.strip()) < 2:
            return SentimentResult(
                text=text,
                sentiment=SentimentLabel.NEUTRAL,
                confidence=0.0,
                language=Language.UNKNOWN,
            )

        # Detect language
        language = self.detect_language(text)

        # Choose model based on language
        if language in [Language.ARABIC, Language.DARIJA]:
            try:
                result = self.arabic_pipeline(text[:512])[0]  # Truncate to max length
                sentiment = self._map_arabic_label(result["label"])
                confidence = result["score"]
            except Exception as e:
                print(f"Arabic model error: {e}, falling back to multilingual")
                result = self.multilingual_pipeline(text[:512])[0]
                sentiment = self._map_multilingual_label(result["label"])
                confidence = result["score"]
        else:
            try:
                result = self.multilingual_pipeline(text[:512])[0]
                sentiment = self._map_multilingual_label(result["label"])
                confidence = result["score"]
            except Exception as e:
                print(f"Multilingual model error: {e}")
                return SentimentResult(
                    text=text,
                    sentiment=SentimentLabel.NEUTRAL,
                    confidence=0.0,
                    language=language,
                )

        return SentimentResult(
            text=text,
            sentiment=sentiment,
            confidence=confidence,
            language=language,
        )

    def analyze_batch(self, texts: list[str], batch_size: int = 32) -> list[SentimentResult]:
        """
        Analyze sentiment of multiple texts efficiently.

        Groups texts by language for batch processing.

        Args:
            texts: List of texts to analyze
            batch_size: Number of texts to process at once

        Returns:
            List of SentimentResult objects
        """
        if not texts:
            return []

        # Detect languages and group texts
        results = [None] * len(texts)
        arabic_indices = []
        arabic_texts = []
        other_indices = []
        other_texts = []

        for i, text in enumerate(texts):
            if not text or len(text.strip()) < 2:
                results[i] = SentimentResult(
                    text=text or "",
                    sentiment=SentimentLabel.NEUTRAL,
                    confidence=0.0,
                    language=Language.UNKNOWN,
                )
                continue

            lang = self.detect_language(text)
            if lang in [Language.ARABIC, Language.DARIJA]:
                arabic_indices.append(i)
                arabic_texts.append((text[:512], lang))
            else:
                other_indices.append(i)
                other_texts.append((text[:512], lang))

        # Process Arabic texts
        if arabic_texts:
            try:
                arabic_results = self.arabic_pipeline(
                    [t[0] for t in arabic_texts],
                    batch_size=batch_size,
                )
                for idx, (ar_result, (text, lang)) in zip(arabic_indices, zip(arabic_results, arabic_texts)):
                    results[idx] = SentimentResult(
                        text=texts[idx],
                        sentiment=self._map_arabic_label(ar_result["label"]),
                        confidence=ar_result["score"],
                        language=lang,
                    )
            except Exception as e:
                print(f"Arabic batch error: {e}")
                # Fall back to individual processing
                for idx, (text, lang) in zip(arabic_indices, arabic_texts):
                    results[idx] = self.analyze_text(texts[idx])

        # Process other texts
        if other_texts:
            try:
                other_results = self.multilingual_pipeline(
                    [t[0] for t in other_texts],
                    batch_size=batch_size,
                )
                for idx, (ml_result, (text, lang)) in zip(other_indices, zip(other_results, other_texts)):
                    results[idx] = SentimentResult(
                        text=texts[idx],
                        sentiment=self._map_multilingual_label(ml_result["label"]),
                        confidence=ml_result["score"],
                        language=lang,
                    )
            except Exception as e:
                print(f"Multilingual batch error: {e}")
                # Fall back to individual processing
                for idx, (text, lang) in zip(other_indices, other_texts):
                    results[idx] = self.analyze_text(texts[idx])

        return results


# Singleton instance for reuse
_analyzer_instance: Optional[MultilingualSentimentAnalyzer] = None


def get_analyzer() -> MultilingualSentimentAnalyzer:
    """Get or create the global sentiment analyzer instance."""
    global _analyzer_instance
    if _analyzer_instance is None:
        _analyzer_instance = MultilingualSentimentAnalyzer()
    return _analyzer_instance
