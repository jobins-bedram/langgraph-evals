import { viteBundler } from '@vuepress/bundler-vite'
import { defaultTheme } from '@vuepress/theme-default'
import { defineUserConfig } from 'vuepress'

export default defineUserConfig({
  lang: 'en-US',
  title: 'langgraph-evals',
  description: 'Evaluation, cassette recording, and assertion framework for LangGraph agents.',
  base: '/langgraph-evals/',
  bundler: viteBundler({
    viteOptions: {
      ssr: {
        noExternal: ['@vuepress/theme-helper'],
      },
    },
  }),
  theme: defaultTheme({
    repo: 'jobins-bedram/langgraph-evals',
    navbar: [
      { text: 'Guide', link: '/guide/getting-started.html' },
      { text: 'Assertions', link: '/guide/assertions.html' },
      { text: 'Cassettes', link: '/guide/cassettes.html' },
    ],
    sidebar: {
      '/guide/': [
        {
          text: 'Guide',
          children: [
            '/guide/getting-started.md',
            '/guide/core.md',
            '/guide/cassettes.md',
            '/guide/assertions.md',
            '/guide/fakes.md',
            '/guide/recordable.md',
          ],
        },
      ],
    },
  }),
})
