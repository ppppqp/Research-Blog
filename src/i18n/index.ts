import type { UIStrings } from "./types";

export { tplStr } from "./format";

const modules = import.meta.glob<{ default: UIStrings }>("./lang/*.ts", {
  eager: true,
});

const translations: Record<string, UIStrings> = {};
for (const [path, mod] of Object.entries(modules)) {
  const locale = path.slice("./lang/".length, -".ts".length);
  translations[locale] = mod.default;
}

/** Returns UI strings for the given locale, falling back to English. */
export function useTranslations(locale: string = "en"): UIStrings {
  return translations[locale] ?? translations["en"];
}

/** One static route per language; English retains its existing unprefixed URLs. */
export const LOCALES = ["en", "zh"] as const;
export function getLocalePaths() {
  return LOCALES.map(locale => ({
    params: { locale: locale === "en" ? undefined : locale },
  }));
}
