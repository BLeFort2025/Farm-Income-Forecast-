/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        ofa: {
          crimson: '#D7182A',
          valencia: '#DC4949',
          bluewood: '#334B58',
          'bluewood-dark': '#22343E',
          tulip: '#ECA842',
          champagne: '#EDE6DE',
          canvas: '#FAF8F5',
          ink: '#1A242B',
        },
      },
      fontFamily: {
        display: ['Montserrat', 'Arial', 'sans-serif'],
        sans: ['Roboto', 'Arial', 'sans-serif'],
      },
    },
  },
  plugins: [],
};
