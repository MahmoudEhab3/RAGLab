import importlib
from pathlib import Path
from string import Template


class TemplateParser:
    def __init__(
        self,
        language: str | None = None,
        default_language: str = "en",
    ):
        self.current_path = Path(__file__).parent
        self.default_language = default_language
        self.language = default_language

        self.set_language(language)

    def set_language(self, language: str | None) -> None:
        language = language or self.default_language
        language_path = self.current_path / "locales" / language

        if language_path.is_dir():
            self.language = language
        else:
            self.language = self.default_language

    def get(
        self,
        group: str,
        key: str,
        variables: dict | None = None,
    ) -> str | None:
        if not group or not key:
            return None

        language = self.language
        group_path = self.current_path / "locales" / language / f"{group}.py"

        if not group_path.is_file():
            return None

        module_name = f"stores.llm.templates.locales.{language}.{group}"
        module = importlib.import_module(module_name)

        template = getattr(module, key, None)

        if not isinstance(template, Template):
            return None

        return template.substitute(variables or {})
