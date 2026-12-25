import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';

// Els enllaços escrits dins del contingut (.md/.mdx) porten `/weightspace-lab/`
// escrit a mà: si canvia `base`, cal canviar-los també.
export default defineConfig({
  site: 'https://narcisplan16.github.io',
  base: '/weightspace-lab',
  trailingSlash: 'always',
  integrations: [
    starlight({
      title: 'WeightSpace Lab',
      description:
        "Explora els pesos d'un model, modifica'ls a mà o amb un LLM i mesura què millora i què empitjora.",
      locales: { root: { label: 'Català', lang: 'ca' } },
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
          label: 'Ús',
          items: [
            { label: 'Inici', slug: 'docs' },
            'docs/installacio',
            'docs/explorador-de-pesos',
            'docs/iterar-amb-un-llm',
            'docs/arquitectures',
          ],
        },
        { label: 'Codi', items: ['docs/disseny-intern', 'docs/desenvolupament'] },
      ],
    }),
  ],
});
