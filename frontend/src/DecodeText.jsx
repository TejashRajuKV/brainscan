import React from 'react';

export default function DecodeText({ text }) {
  let index = 0;
  return (
    <>
      <span className="visually-hidden">{text}</span>
      <span aria-hidden="true" data-decode>
        {text.split(/(\s+)/).map((word, wordIndex) => (
          /^\s+$/.test(word) ? word : (
            <span className="decode-word" key={wordIndex}>
              {Array.from(word, (character, characterIndex) => (
                <span className="decode-character" style={{ '--decode-delay': `${index++ * 27}ms` }} key={characterIndex}>{character}</span>
              ))}
            </span>
          )
        ))}
      </span>
    </>
  );
}
