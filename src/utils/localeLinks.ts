import { getCollection } from "astro:content";
import { getRelativeLocaleUrl } from "astro:i18n";
import { getPostSlug, getPostUrl } from "./getPostPaths";
import { getSortedPosts } from "./getSortedPosts";
import { stripBase, stripLocale } from "./withBase";

export async function getLocaleLinks(pathname: string, locale: string) {
  const path = stripLocale(stripBase(pathname), locale).replace(/\/+$/, "");
  if (path.startsWith("/posts/") && !/^\/posts\/\d+$/.test(path)) {
    const posts = await getCollection("posts");
    const current = getSortedPosts(posts, locale).find(
      post => `/posts${getPostSlug(post.id, post.filePath)}` === decodeURI(path)
    );
    if (!current) return [];
    const key = current.data.translationKey ?? current.id.replace(/^zh\//, "");
    return ["en", "zh"].flatMap(lang => {
      const post = getSortedPosts(posts, lang).find(
        post =>
          (post.data.translationKey ?? post.id.replace(/^zh\//, "")) === key
      );
      return post
        ? [{ lang, href: getPostUrl(post.id, post.filePath, lang) }]
        : [];
    });
  }
  if (path === "/404") return [];
  return ["en", "zh"].map(lang => ({
    lang,
    href: getRelativeLocaleUrl(lang, path),
  }));
}
