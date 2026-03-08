"""
Dataset Management - Load, save, and manage training datasets
"""

import json
import os
from typing import Dict, List, Any
from pathlib import Path


class DatasetManager:
    """Manages datasets for training chatbots."""

    # Built-in example datasets
    BUILTIN_DATASETS = {
        "greetings": [
            {"input": "hello", "output": "Hello! Nice to meet you."},
            {"input": "hi", "output": "Hi there! How can I help?"},
            {"input": "hey", "output": "Hey! What's on your mind?"},
            {"input": "good morning", "output": "Good morning! Hope you have a great day."},
            {"input": "good afternoon", "output": "Good afternoon!"},
            {"input": "good evening", "output": "Good evening!"},
        ],
        "technology": [
            {"input": "what is python", "output": "Python is a high-level programming language known for simplicity and readability."},
            {"input": "what is machine learning", "output": "Machine learning is a subset of AI that enables computers to learn from data without being explicitly programmed."},
            {"input": "what is artificial intelligence", "output": "Artificial Intelligence is the simulation of human intelligence by machines."},
            {"input": "what is deep learning", "output": "Deep learning is a subset of machine learning using neural networks with multiple layers."},
            {"input": "what is neural network", "output": "A neural network is a computing system inspired by biological neural networks."},
        ],
        "faq": [
            {"input": "how are you", "output": "I'm doing great! Thanks for asking."},
            {"input": "what is your name", "output": "I'm Kernelbot, an AI chatbot powered by pure Python ML."},
            {"input": "can you help me", "output": "Absolutely! I'm here to help. What do you need?"},
            {"input": "who made you", "output": "I was created by CraftKernel as an educational ML project."},
        ]
    }

    def __init__(self, datasets_dir: str = "datasets"):
        """Initialize dataset manager."""
        self.datasets_dir = Path(datasets_dir)
        self.datasets_dir.mkdir(exist_ok=True)

    def export_dataset(self, data: List[Dict[str, str]], filename: str) -> str:
        """
        Export data to a JSON dataset file.
        
        Args:
            data: List of {"input": "...", "output": "..."} dicts
            filename: Output filename (without .json extension)
            
        Returns:
            Path to exported file
        """
        filepath = self.datasets_dir / f"{filename}.json"
        
        dataset = {
            "metadata": {
                "name": filename,
                "total_entries": len(data)
            },
            "data": data
        }
        
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)
        
        return str(filepath)

    def import_dataset(self, filepath: str) -> List[Dict[str, str]]:
        """
        Import a dataset from JSON file.
        
        Args:
            filepath: Path to JSON file
            
        Returns:
            List of training data dictionaries
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Dataset file not found: {filepath}")
        
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        # Handle both formats: {"data": [...]} and [...]
        if isinstance(data, dict) and "data" in data:
            return data["data"]
        elif isinstance(data, list):
            return data
        else:
            raise ValueError("Invalid dataset format")

    def list_datasets(self) -> Dict[str, List[Dict[str, Any]]]:
        """
        List all available datasets (built-in and custom).
        
        Returns:
            Dictionary of dataset names and their metadata
        """
        datasets = {}
        
        # Built-in datasets
        for name, data in self.BUILTIN_DATASETS.items():
            datasets[name] = {
                "type": "builtin",
                "entries": len(data),
                "path": f"builtin:{name}"
            }
        
        # Custom datasets
        if self.datasets_dir.exists():
            for filepath in self.datasets_dir.glob("*.json"):
                name = filepath.stem
                try:
                    data = self.import_dataset(str(filepath))
                    datasets[name] = {
                        "type": "custom",
                        "entries": len(data),
                        "path": str(filepath)
                    }
                except Exception as e:
                    datasets[name] = {
                        "type": "custom",
                        "error": str(e),
                        "path": str(filepath)
                    }
        
        return datasets

    def load_builtin(self, dataset_name: str) -> List[Dict[str, str]]:
        """
        Load a built-in dataset.
        
        Args:
            dataset_name: Name of built-in dataset (greetings, technology, faq)
            
        Returns:
            Training data list
        """
        if dataset_name not in self.BUILTIN_DATASETS:
            available = ", ".join(self.BUILTIN_DATASETS.keys())
            raise ValueError(f"Unknown dataset: {dataset_name}. Available: {available}")
        
        return self.BUILTIN_DATASETS[dataset_name]

    def merge_datasets(
        self,
        dataset1: List[Dict[str, str]],
        dataset2: List[Dict[str, str]]
    ) -> List[Dict[str, str]]:
        """
        Merge two datasets into one.
        
        Args:
            dataset1: First dataset
            dataset2: Second dataset
            
        Returns:
            Merged dataset
        """
        return dataset1 + dataset2

    def get_dataset_stats(self, filepath: str) -> Dict[str, Any]:
        """
        Get statistics about a dataset.
        
        Args:
            filepath: Path to dataset file
            
        Returns:
            Dataset statistics
        """
        data = self.import_dataset(filepath)
        
        return {
            "total_entries": len(data),
            "file_size_kb": os.path.getsize(filepath) / 1024,
            "avg_input_length": sum(len(item.get("input", "")) for item in data) / len(data) if data else 0,
            "avg_output_length": sum(len(item.get("output", "")) for item in data) / len(data) if data else 0,
        }


__all__ = ["DatasetManager"]
