import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

// Links written inside the content (.md/.mdx) have `/weightspace-lab/` typed by
// hand: if `base` changes, change them too.
export default defineConfig({
  site: 'https://narcisplan16.github.io',
  base: '/weightspace-lab',
  trailingSlash: 'always',
  integrations: [
    starlight({
      title: 'WeightSpace Lab',
      description:
        "Explore a model's weights, change them by hand or with an LLM, and measure what gets better and what gets worse.",
      // English at the root, Catalan under /ca/. Both use the same file names.
      locales: { root: { label: 'English', lang: 'en' }, ca: { label: 'Català', lang: 'ca' } },
      logo: {
        light: './src/assets/logo-horitzontal.svg',
        dark: './src/assets/logo-horitzontal-fosc.svg',
        replacesTitle: true,
      },
      favicon: '/favicon.svg',
      social: [
        { icon: 'github', label: 'GitHub', href: 'https://github.com/NarcisPlan16/weightspace-lab' },
      ],
      customCss: ['@fontsource-variable/public-sans', './src/styles/custom.css'],
      components: {
        Footer: './src/components/Footer.astro',
        SocialIcons: './src/components/SocialIcons.astro',
      },
      sidebar: [
        {
          label: 'Using it',
          translations: { ca: 'Ús' },
          items: [
            { label: 'Home', translations: { ca: 'Inici' }, slug: 'docs' },
            'docs/installation',
            'docs/open-your-network',
            'docs/measure-your-network',
            'docs/bring-your-own-network',
            'docs/weight-explorer',
            'docs/iterate-with-llm',
            'docs/protocols',
            'docs/releases',
          ],
        },
        { label: 'Code', translations: { ca: 'Codi' }, items: ['docs/internals', 'docs/development'] },
      ],
    }),
  ],
});
