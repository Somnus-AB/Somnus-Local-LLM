import { describe, expect, it } from 'vitest';
import { buildWindowsCaptureScript, captureScreen, summarizePowerShellError } from '../../src/server/vision/screen';

describe('screen capture', () => {
  it('builds a DPI-aware, all-monitor PowerShell capture with high-quality downscaling', () => {
    const script = buildWindowsCaptureScript();
    expect(script).toContain('SetProcessDPIAware');
    expect(script.indexOf('SetProcessDPIAware()')).toBeLessThan(script.indexOf('VirtualScreen'));
    expect(script).toContain('[System.Windows.Forms.SystemInformation]::VirtualScreen');
    expect(script).toContain('CopyFromScreen($vs.Left, $vs.Top');
    expect(script).toContain('HighQualityBicubic');
    expect(script).toContain('$env:LC_SCREEN_OUT');
    expect(script).toContain('$env:LC_SCREEN_MAX_WIDTH');
    expect(script).toContain('ImageFormat]::Png');
    // encodable as -EncodedCommand (UTF-16LE base64) well below the Windows command line limit
    expect(Buffer.from(script, 'utf16le').toString('base64').length).toBeLessThan(8000);
  });

  it('summarizes PowerShell error records', () => {
    const stderr = [
      'Exception calling "CopyFromScreen" with "6" argument(s): "The handle is invalid"',
      'At line:14 char:9',
      '+   try { $g.CopyFromScreen(...) }',
      '+ CategoryInfo          : NotSpecified: (:) [], MethodInvocationException',
      '+ FullyQualifiedErrorId : Win32Exception',
    ].join('\r\n');
    expect(summarizePowerShellError(stderr)).toBe('The handle is invalid');
    expect(summarizePowerShellError('')).toBe('');
  });

  it('rejects immediately when already aborted', async () => {
    const controller = new AbortController();
    controller.abort();
    await expect(captureScreen({ signal: controller.signal })).rejects.toMatchObject({ name: 'AbortError' });
  });

  // Captures the real screen: opt-in only (LOCALCLAUDE_TEST_SCREEN=1).
  it.skipIf(process.env.LOCALCLAUDE_TEST_SCREEN !== '1')('captures the real screen as a PNG within maxWidth', async () => {
    const shot = await captureScreen({ maxWidth: 800 });
    expect(shot.width).toBeGreaterThan(0);
    expect(shot.width).toBeLessThanOrEqual(800);
    expect(shot.height).toBeGreaterThan(0);
    expect(shot.data.subarray(1, 4).toString('latin1')).toBe('PNG');
  });
});
