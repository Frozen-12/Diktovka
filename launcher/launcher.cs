// «Диктовка.exe» — маленький лаунчер: запускает diktovka.py через pythonw.exe из соседней папки venv.
// Ничего не делает сам: ни окна, ни консоли; аргументы командной строки передаёт скрипту как есть.
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("Диктовка")]
[assembly: AssemblyDescription("Голосовой ввод в любое окно")]
[assembly: AssemblyProduct("Диктовка")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

namespace DiktovkaLauncher
{
    static class Program
    {
        [STAThread]
        static int Main(string[] args)
        {
            string dir = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
            string py = Path.Combine(dir, @"venv\Scripts\pythonw.exe");
            string script = Path.Combine(dir, "diktovka.py");

            if (!File.Exists(py) || !File.Exists(script))
            {
                MessageBox.Show(
                    "Рядом с «Диктовка.exe» нет venv\\Scripts\\pythonw.exe или diktovka.py.\n\n" +
                    "Распакуйте папку «Диктовка» целиком или запустите install.ps1 из репозитория.",
                    "Диктовка", MessageBoxButtons.OK, MessageBoxIcon.Error);
                return 1;
            }

            var cmd = new StringBuilder();
            cmd.Append('"').Append(script).Append('"');
            foreach (string a in args)
            {
                cmd.Append(' ');
                if (a.Length == 0)
                    cmd.Append("\"\"");
                else if (a.IndexOfAny(new[] { ' ', '\t', '"' }) >= 0)
                    cmd.Append('"').Append(a.Replace("\"", "\\\"")).Append('"');
                else
                    cmd.Append(a);
            }

            var psi = new ProcessStartInfo(py, cmd.ToString());
            psi.WorkingDirectory = dir;
            psi.UseShellExecute = false;
            psi.CreateNoWindow = true;
            Process.Start(psi);
            return 0;
        }
    }
}
