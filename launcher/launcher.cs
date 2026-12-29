// «Диктовка.exe» — маленький лаунчер: запускает diktovka.py через pythonw.exe из этой же папки.
// Ничего не делает сам: ни окна, ни консоли; аргументы командной строки передаёт скрипту как есть.
//
// Важно: запускаем НАПРЯМУЮ базовый pythonw.exe (путь берём из venv\pyvenv.cfg, строка home),
// а не venv\Scripts\pythonw.exe. Тот является «редиректором» и создаёт второй процесс-python,
// из-за чего в системе висели два одинаковых процесса diktovka.py (и антивирусы видели цепочку
// «diktovka.py > diktovka.py»). Пакеты из venv подключаем через PYTHONPATH.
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
        // читает "home = ..." из venv\pyvenv.cfg
        static string ReadVenvHome(string cfgPath)
        {
            if (!File.Exists(cfgPath))
                return null;
            foreach (string raw in File.ReadAllLines(cfgPath))
            {
                string line = raw.Trim();
                if (!line.StartsWith("home", StringComparison.OrdinalIgnoreCase))
                    continue;
                int eq = line.IndexOf('=');
                if (eq < 0)
                    continue;
                string home = line.Substring(eq + 1).Trim();
                if (home.Length > 0)
                    return home;
            }
            return null;
        }

        [STAThread]
        static int Main(string[] args)
        {
            string dir = Path.GetDirectoryName(Assembly.GetExecutingAssembly().Location);
            string script = Path.Combine(dir, "diktovka.py");
            string venv = Path.Combine(dir, "venv");
            string venvPy = Path.Combine(venv, @"Scripts\pythonw.exe");

            // базовый pythonw.exe из venv\pyvenv.cfg; если не нашли – обычный venv-редиректор
            string py = null;
            string home = ReadVenvHome(Path.Combine(venv, "pyvenv.cfg"));
            if (home != null)
            {
                string basePy = Path.Combine(home, "pythonw.exe");
                if (File.Exists(basePy))
                    py = basePy;
            }
            bool direct = py != null;
            if (!direct)
                py = venvPy;

            if (!File.Exists(py) || !File.Exists(script))
            {
                MessageBox.Show(
                    "Рядом с «Диктовка.exe» нет окружения (venv) или diktovka.py.\n\n" +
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
            if (direct)
            {
                // как это делает activate: venv в VIRTUAL_ENV, его пакеты – в PYTHONPATH
                string sitePackages = Path.Combine(venv, @"Lib\site-packages");
                string oldPath = psi.EnvironmentVariables["PYTHONPATH"];
                psi.EnvironmentVariables["PYTHONPATH"] = string.IsNullOrEmpty(oldPath)
                    ? sitePackages
                    : sitePackages + ";" + oldPath;
                psi.EnvironmentVariables["VIRTUAL_ENV"] = venv;
                psi.EnvironmentVariables.Remove("PYTHONHOME");
            }
            Process.Start(psi);
            return 0;
        }
    }
}
