import type { APIRoute } from "astro";
import { getLocalePaths } from "@/i18n";
import rss from "@astrojs/rss";
import { getCollection } from "astro:content";
import { getSortedPosts } from "@/utils/getSortedPosts";
import { getPostUrl } from "@/utils/getPostPaths";
import config from "@/config";

export const getStaticPaths = getLocalePaths;

export const GET: APIRoute = async ({ params }) => {
  const locale = params.locale ?? "en";
  const posts = await getCollection("posts");
  const sortedPosts = getSortedPosts(posts, locale);

  return rss({
    title: config.site.title,
    description:
      locale === "zh"
        ? "系统、GPU 与底层编程学习笔记。"
        : config.site.description,
    customData: `<language>${locale === "zh" ? "zh-CN" : "en"}</language>`,
    site: config.site.url,
    items: sortedPosts.map(({ data, id, filePath }) => ({
      link: getPostUrl(id, filePath, locale),
      title: data.title,
      description: data.description,
      pubDate: new Date(data.modDatetime ?? data.pubDatetime),
    })),
  });
};
