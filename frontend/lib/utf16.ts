/**
 * UTF-16 string slicing helpers aligned with backend UTF-16 span provenance.
 * JavaScript strings natively index in UTF-16 code units.
 */

export function sliceUtf16(text: string, startUtf16: number, endUtf16: number): string {
  if (startUtf16 < 0 || endUtf16 < startUtf16 || endUtf16 > text.length) {
    return "";
  }
  return text.slice(startUtf16, endUtf16);
}

export function utf16Length(text: string): number {
  return text.length;
}
