import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{js,ts,jsx,tsx,mdx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ['"IBM Plex Sans"', "ui-sans-serif", "system-ui", "sans-serif"],
        mono: ['"IBM Plex Mono"', "ui-monospace", "SFMono-Regular", "monospace"],
      },
      colors: {
        ground: "#f9fbfc",
        surface: "#ffffff",
        raised: "#f4f6f8",
        active: "#ebedee",
        ink: "#131416",
        muted: "#5d5f60",
        line: "#e8eaec",
        rule: "#f0f1f2",
        control: "#cdced1",
        accent: "#1b6c80",
        fern: "#1e7b4f",
        clay: "#c4242a",
        honey: "#92400e",
      },
    },
  },
  plugins: [],
};

export default config;
